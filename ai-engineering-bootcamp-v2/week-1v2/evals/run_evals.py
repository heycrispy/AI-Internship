"""TRACE step 5 (Enforce): run the suite and save a scored result the Streamlit page can show.

  python -m evals.run_evals --label after --repeat 3        # collect fresh traces, then score
  python -m evals.run_evals --label before --score-only     # re-score saved traces (no API calls)

Writes evals/results/<label>.json: per-check pass rates, the F1 headline metric, per-case results.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from evals.checks import run_checks
from evals.collect import TRACES_DIR, collect

RESULTS_DIR = Path(__file__).resolve().parent / "results"
HEADLINE = "F1 no_invented_args"


def score(label: str) -> dict:
    traces = [json.loads(l) for l in (TRACES_DIR / f"{label}.jsonl").read_text().splitlines()]
    per_check: dict[str, list[bool]] = defaultdict(list)
    cases = []
    for t in traces:
        r = run_checks(t)
        for name, v in r.items():
            per_check[name].append(v["pass"])
        cases.append({"case_id": t["case_id"], "run": t["run"], "tags": t["tags"],
                      "passed": all(v["pass"] for v in r.values()), "checks": r,
                      "answer": "\n---\n".join(turn["answer"] or ""
                                               for s in t["sessions"] for turn in s["turns"])})
    checks = {k: {"passed": sum(v), "total": len(v), "rate": round(sum(v) / len(v), 3)}
              for k, v in sorted(per_check.items())}
    f1_fail = sum(1 for c in cases if HEADLINE in c["checks"] and not c["checks"][HEADLINE]["pass"])
    f1_total = sum(1 for c in cases if HEADLINE in c["checks"])
    result = {
        "label": label,
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": traces[0]["model"] if traces else None,
        "traces": len(traces),
        "cases_fully_passing": sum(c["passed"] for c in cases),
        "headline": {"name": "F1: acts on details the customer never gave",
                     "failures": f1_fail, "applicable": f1_total,
                     "failure_rate": round(f1_fail / f1_total, 3) if f1_total else None},
        "checks": checks,
        "cases": cases,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{label}.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--cases", default="")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    if not a.score_only:
        asyncio.run(collect(a.label, a.repeat, set(filter(None, a.cases.split(","))) or None))
    r = score(a.label)
    h = r["headline"]
    print(f"\n{r['label']}: {r['cases_fully_passing']}/{r['traces']} traces pass every check")
    print(f"HEADLINE {h['name']}: {h['failures']}/{h['applicable']} traces fail "
          f"({h['failure_rate']:.0%})")
    for k, v in r["checks"].items():
        print(f"  {v['passed']:>3}/{v['total']:<3} {v['rate']:>6.0%}  {k}")


if __name__ == "__main__":
    main()
