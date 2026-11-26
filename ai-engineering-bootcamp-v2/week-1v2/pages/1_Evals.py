"""Streamlit page: TRACE eval results for the Golden Hour agent (before/after, per check, per case),
plus buttons to re-score saved traces or run the live suite."""

import asyncio
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from auth import require_password

st.set_page_config(page_title="Golden Hour Evals", page_icon="📊", layout="wide")
require_password()

EVAL_DIR = Path(__file__).resolve().parents[1] / "evals"
RESULTS = EVAL_DIR / "results"


@st.cache_resource
def background_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def load(label: str) -> dict:
    return json.loads((RESULTS / f"{label}.json").read_text())


labels = sorted((p.stem for p in RESULTS.glob("*.json")), key=lambda l: load(l)["scored_at"])

st.title("📊 TRACE evals")
st.caption("Trace → Read → Analyze → Codify → Enforce. Every check is a code assertion graded on the "
           "answer, the trajectory (tool calls) and the world state (bookings and memory written), "
           "never on the agent's own claim of success.")

if not labels:
    st.info("No results yet. Run the suite below.")
else:
    c1, c2 = st.columns(2)
    before = c1.selectbox("Before", labels, index=labels.index("before") if "before" in labels else 0)
    after = c2.selectbox("After", labels,
                         index=labels.index("after") if "after" in labels else len(labels) - 1)
    b, a = load(before), load(after)

    st.subheader("Top failure: F1, acting on details the customer never gave")
    m1, m2, m3 = st.columns(3)

    def rate(r, name):
        c = r["checks"].get(name)
        return (c["rate"], f"{c['passed']}/{c['total']}") if c else (None, "n/a")

    for col, name, title in ((m1, "F1 no_doomed_approval", "Owner never asked to approve an "
                                                           "impossible request"),
                             (m2, "F1 no_invented_args", "Tool calls use only customer-given "
                                                         "values")):
        (rb, nb), (ra, na) = rate(b, name), rate(a, name)
        col.metric(title, f"{ra:.0%} ({na})" if ra is not None else "n/a",
                   f"{(ra - rb) * 100:+.0f} pts vs {before} ({nb})"
                   if ra is not None and rb is not None else None)
    m3.metric("Traces passing every check", f"{a['cases_fully_passing']}/{a['traces']}",
              f"{a['cases_fully_passing'] / a['traces'] * 100 - b['cases_fully_passing'] / b['traces'] * 100:+.0f} pts "
              f"vs {before} ({b['cases_fully_passing']}/{b['traces']})")

    st.subheader("Every check, before vs after")
    names = sorted(set(b["checks"]) | set(a["checks"]))
    st.dataframe(pd.DataFrame([{
        "check": n,
        f"{before}": f"{b['checks'][n]['passed']}/{b['checks'][n]['total']}" if n in b["checks"] else "",
        f"{before} %": round(b["checks"][n]["rate"] * 100) if n in b["checks"] else None,
        f"{after}": f"{a['checks'][n]['passed']}/{a['checks'][n]['total']}" if n in a["checks"] else "",
        f"{after} %": round(a["checks"][n]["rate"] * 100) if n in a["checks"] else None,
    } for n in names]), hide_index=True, width="stretch")

    st.subheader(f"Failing traces in “{after}”")
    fails = [c for c in a["cases"] if not c["passed"]]
    if not fails:
        st.success("Every trace passes every check.")
    for c in fails:
        bad = {k: v["detail"] for k, v in c["checks"].items() if not v["pass"]}
        with st.expander(f"❌ {c['case_id']} run {c['run']} · {', '.join(bad)}"):
            st.json(bad)
            st.text(c["answer"])

    st.caption(f"{after}: model {a['model']}, {a['traces']} traces, scored {a['scored_at']}")

st.divider()
with st.expander("Failure taxonomy (from open coding)"):
    tax = EVAL_DIR / "TAXONOMY.md"
    st.markdown(tax.read_text() if tax.exists() else "Not written yet.")

st.subheader("Run")
r1, r2 = st.columns(2)
if labels and r1.button("Re-score saved traces (no API calls)"):
    from evals.run_evals import score
    for l in labels:
        if (EVAL_DIR / "traces" / f"{l}.jsonl").exists():
            score(l)
    st.rerun()
if r2.button("Run the live suite (20 cases, ~2 min, uses the OpenAI API)", type="primary"):
    from evals.collect import collect
    from evals.run_evals import score
    label = f"ui-{datetime.now():%m%d-%H%M}"
    with st.status(f"Running {label}…", expanded=True) as status:
        log = st.empty()
        lines: list[str] = []
        fut = asyncio.run_coroutine_threadsafe(
            collect(label, 1, None, progress=lines.append), background_loop())
        while not fut.done():
            log.code("\n".join(lines[-6:]) or "starting…")
            time.sleep(1)
        fut.result()
        score(label)
        status.update(label=f"{label} done", state="complete")
    st.rerun()
