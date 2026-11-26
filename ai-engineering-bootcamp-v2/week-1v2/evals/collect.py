"""TRACE step 1 (Trace): run every case against the real agent and save FULL traces.

A trace holds: the user turns, every Think / Act / Observe / Approval step with tool arguments and
results, the final answers, and the environment outcome (world state): booking requests written
and the memory store before and after. Each case runs in its own temporary bookings file and
memory store, so the world-state diff belongs to that case alone.

Run:  python -m evals.collect --label baseline [--repeat 3] [--cases C03,C18]
Writes evals/traces/<label>.jsonl (one trace per line).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from agent_runner import AgentSession
from golden_hour_agent import agent as agent_mod
from golden_hour_agent import memory

EVAL_DIR = Path(__file__).resolve().parent
CASES_FILE = EVAL_DIR / "cases.jsonl"
TRACES_DIR = EVAL_DIR / "traces"


def load_cases(only: set[str] | None = None) -> list[dict]:
    cases = [json.loads(l) for l in CASES_FILE.read_text().splitlines() if l.strip()]
    return [c for c in cases if not only or c["id"] in only]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


async def run_case(case: dict, run: int) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix=f"eval_{case['id']}_"))
    bookings = tmp / "bookings.jsonl"
    old_store, old_bookings = memory.STORE, agent_mod.BOOKINGS_FILE
    memory.use_store(memory.JsonStore(tmp / "profiles.json"))
    agent_mod.BOOKINGS_FILE = bookings
    started = time.time()
    sessions_out = []
    error = None
    try:
        memory_before = memory.all_profiles()
        for turns in case["sessions"]:
            session = AgentSession()  # a brand-new conversation for every session
            turns_out = []
            for text in turns:
                result = await session.ask(text)
                turn = {"user": text, "steps": [asdict(s) for s in result.steps],
                        "answer": result.answer, "approval": None}
                guard = 0
                while result.pending and guard < 3:  # the "owner" decides, per the case
                    guard += 1
                    decision = bool(case.get("approve", False))
                    turn["approval"] = {"tool": result.pending.tool, "args": result.pending.args,
                                        "approved": decision}
                    result = await session.decide(result.pending, decision)
                    turn["steps"] += [asdict(s) for s in result.steps]
                    turn["answer"] = result.answer or turn["answer"]
                turns_out.append(turn)
            sessions_out.append({"turns": turns_out})
        memory_after = memory.all_profiles()
    except Exception as exc:  # a crash is a trace too
        error = f"{type(exc).__name__}: {exc}"
        memory_after = memory.all_profiles()
    finally:
        memory.use_store(old_store)
        agent_mod.BOOKINGS_FILE = old_bookings
    return {
        "case_id": case["id"], "run": run, "tags": case.get("tags", []),
        "expect": case.get("expect", {}), "model": agent_mod.MODEL_NAME,
        "sessions": sessions_out, "error": error,
        "world": {"bookings_written": _read_jsonl(bookings),
                  "memory_before": memory_before, "memory_after": memory_after},
        "seconds": round(time.time() - started, 1),
    }


async def collect(label: str, repeat: int = 1, only: set[str] | None = None,
                  progress=print) -> Path:
    agent_mod.ensure_kb_ingested()
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    out = TRACES_DIR / f"{label}.jsonl"
    out.write_text("")
    cases = load_cases(only)
    for r in range(repeat):
        for case in cases:
            trace = await run_case(case, r)
            with out.open("a") as fh:
                fh.write(json.dumps(trace, default=str) + "\n")
            progress(f"{case['id']} run {r}: {trace['seconds']}s"
                     + (f" ERROR {trace['error']}" if trace["error"] else ""))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--cases", default="")
    a = ap.parse_args()
    print(asyncio.run(collect(a.label, a.repeat, set(filter(None, a.cases.split(","))) or None)))
