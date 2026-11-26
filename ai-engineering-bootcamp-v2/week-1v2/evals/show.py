"""Print traces in a readable form for open coding.  python -m evals.show baseline [C05]"""
import json, sys
from pathlib import Path
label, only = sys.argv[1], set(sys.argv[2:])
for line in (Path(__file__).parent / "traces" / f"{label}.jsonl").read_text().splitlines():
    t = json.loads(line)
    if only and t["case_id"] not in only:
        continue
    print(f"\n######## {t['case_id']} run {t['run']} {t['tags']} expect={t['expect']}")
    for si, s in enumerate(t["sessions"], 1):
        for turn in s["turns"]:
            print(f"[S{si}] USER: {turn['user']}")
            for st in turn["steps"]:
                if st["kind"] == "ANSWER":
                    continue
                if st["kind"] == "OBSERVE":
                    d = json.dumps(st["data"])
                    print(f"   OBSERVE {st['tool']}: {d[:260]}")
                elif st["kind"] == "ACT":
                    print(f"   ACT {st['tool']} {json.dumps(st['data'])[:200]}")
                else:
                    print(f"   {st['kind']} {st.get('text') or ''}"[:200])
            if turn["approval"]:
                print(f"   >>> approval: {turn['approval']['approved']}")
            print(f"   ANSWER: {turn['answer']}")
    w = t["world"]
    print(f"WORLD bookings={[ (b['status'], b.get('subtotal_usd')) for b in w['bookings_written']]} "
          f"memory_after={[(p['email'], len(p['events']), [n['text'] for n in p['notes']]) for p in w['memory_after']]}"
          + (f" ERROR={t['error']}" if t['error'] else ""))
