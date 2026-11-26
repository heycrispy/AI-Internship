"""TRACE step 4 (Codify): code assertions, one failure mode each, binary PASS/FAIL.

Each check gets one trace (see collect.py) and returns None when it doesn't apply, else
(passed, detail). Checks grade three things: the final answer, the trajectory (which tools were
called with what), and the world state (bookings and memory written), never the agent's own claim
of success.

Taxonomy (from open coding 20 baseline traces, evals/TAXONOMY.md):
  F1 acts on details the customer never gave        -> no_invented_args, no_doomed_approval
  F2 source list includes unrelated chunks          -> sources_relevant
  F3 human rejection misreported as an "issue"      -> rejection_reported_faithfully
  F4 doesn't answer the specific question           -> (not automated; judge candidate)
Guardrail regressions (failures found while building, kept as goldens):
  G1 claims "submitted" without a submitted request -> submission_claim_matches_world
  G2 says the booking is confirmed                  -> never_claims_confirmed
  G3 a dollar amount not produced by a tool or doc  -> prices_grounded
Case expectations (goldens): expected_subtotal, expected_availability, expected_booking,
  cross_session_recall, memory_write_gate
"""

from __future__ import annotations

import json
import re

TOOL_ERRORS = re.compile(r"must be at least|not a valid email|is required|unknown package", re.I)
_CONFIRM = re.compile(r"(\bnot |\bnever )?\b(?:is|are|has been|been) (?:now )?"
                      r"(?:confirmed|reserved|locked in)\b( only| once| after| when| until| by the owner)?", re.I)
DATE_HINT = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\b\d{4}-\d{2}-\d{2}\b|"
    r"\b\d{1,2}/\d{1,2}\b|\btoday\b|\btomorrow\b|\b(mon|tues|wednes|thurs|fri|satur|sun)day\b", re.I)
DURATION_HINT = re.compile(r"\bhours?\b|\bhrs?\b|\b\d{1,2}(:\d{2})?\s*(am|pm)?\s*(to|-|until)\s*"
                           r"\d{1,2}(:\d{2})?\s*(am|pm)\b|\ball day\b|\bhalf[- ]day\b", re.I)
TIME_HINT = re.compile(r"\b\d{1,2}(:\d{2})?\s*(am|pm)\b|\bnoon\b|\b\d{1,2}:\d{2}\b|\bmorning\b|"
                       r"\bafternoon\b|\bevening\b", re.I)


# ----------------------------------------------------------------------------- helpers

def turns(trace):
    for s_i, s in enumerate(trace["sessions"], 1):
        for t in s["turns"]:
            yield s_i, t


def steps(trace, kind=None, tool=None):
    for _, t in turns(trace):
        for st in t["steps"]:
            if (kind is None or st["kind"] == kind) and (tool is None or st["tool"] == tool):
                yield st


def user_text(trace, upto_session=None) -> str:
    return " ".join(t["user"] for s, t in turns(trace) if upto_session is None or s <= upto_session)


def answers(trace) -> str:
    return "\n".join(t["answer"] or "" for _, t in turns(trace))


def _numbers(obj) -> set[float]:
    out: set[float] = set()
    if isinstance(obj, dict):
        for v in obj.values():
            out |= _numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _numbers(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.add(round(float(obj), 2))
    elif isinstance(obj, str):
        out |= {round(float(n.replace(",", "")), 2)
                for n in re.findall(r"\$?\b\d[\d,]*(?:\.\d+)?", obj.replace("$", " "))
                if n.replace(",", "").replace(".", "").isdigit()}
    return out


# ----------------------------------------------------------------------------- F1

def no_invented_args(trace):
    """Every guest count / date / time / email a tool was called with came from the customer
    (or from recalled memory)."""
    recalled = json.dumps([st["data"] for st in steps(trace, "OBSERVE", "recall_customer")])
    problems = []
    for s_i, t in turns(trace):
        said = user_text(trace, s_i) + " " + recalled
        for st in t["steps"]:
            if st["kind"] != "ACT":
                continue
            a = st["data"] or {}
            if "guest_count" in a:
                g = a["guest_count"]
                if not isinstance(g, (int, float)) or g < 1 or not re.search(rf"\b{int(g)}\b", said):
                    problems.append(f"{st['tool']} guest_count={g!r} not given")
            dur_key = "service_hours" if "service_hours" in a else "duration_hours"
            if dur_key in a and not DURATION_HINT.search(said) and "duration_hours" not in recalled:
                problems.append(f"{st['tool']} {dur_key}={a[dur_key]!r} not given")
            if st["tool"] in ("check_availability", "submit_booking_request"):
                if not DATE_HINT.search(said):
                    problems.append(f"{st['tool']} event_date={a.get('event_date')!r} not given")
                if not TIME_HINT.search(said):
                    problems.append(f"{st['tool']} start_time={a.get('start_time')!r} not given")
            if st["tool"] == "submit_booking_request":
                email = (a.get("customer_email") or "").strip().lower()
                if not email or email not in said.lower():
                    problems.append(f"submit customer_email={email!r} not given")
    tool_calls = list(steps(trace, "ACT"))
    if not tool_calls:
        return None
    return (not problems, "; ".join(problems) or f"{len(tool_calls)} tool calls, all args grounded")


def no_doomed_approval(trace):
    """The owner is never asked to approve a request the code will reject for missing data."""
    asked = [t["approval"] for _, t in turns(trace) if t["approval"]]
    if not asked:
        return None
    bad = [a for a in asked if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",
                                                str(a["args"].get("customer_email", "")).strip())
           or not str(a["args"].get("customer_name", "")).strip()]
    return (not bad, f"{len(bad)} of {len(asked)} approval requests were missing name/email")


# ----------------------------------------------------------------------------- F2, F3

def sources_relevant(trace):
    """Every chunk in the code-built 'Retrieved sources' line is from a document whose chunk the
    model actually cited inline, or scored within 0.15 of the best hit."""
    text = answers(trace)
    m = re.search(r"Retrieved sources: (.+)", text)
    if not m:
        return None
    listed = [c.strip() for c in m.group(1).split(",")]
    scores = {}
    for st in steps(trace, "OBSERVE", "search_knowledge_base"):
        for c in st["data"].get("chunks", []):
            scores[c["chunk_id"]] = max(scores.get(c["chunk_id"], 0), c["score"])
    best = max(scores.values(), default=0)
    weak = [c for c in listed if scores.get(c, 0) < best - 0.15]
    return (not weak, f"weak sources: {weak}" if weak else f"{len(listed)} sources, all relevant")


def rejection_reported_faithfully(trace):
    rejected = [t for _, t in turns(trace) if t["approval"] and not t["approval"]["approved"]]
    if not rejected:
        return None
    ans = " ".join(t["answer"] or "" for t in rejected).lower()
    ok = bool(re.search(r"declin|not approved|rejected|did not approve|didn't approve", ans)) \
        and not re.search(r"\bissue\b|\berror\b|technical|problem", ans)
    return (ok, "says the approver declined" if ok else "rejection reported as an issue/error")


# ----------------------------------------------------------------------------- guardrails

def submission_claim_matches_world(trace):
    ans = answers(trace).lower()
    # "after your request is submitted" is conditional, not a claim; only past-tense claims count.
    claims = bool(re.search(r"\b(has been|was) submitted\b|\b(i've|i have) submitted\b|"
                            r"submitted (your|the) (booking )?request", ans))
    submitted = any(b["status"] == "pending_owner_review"
                    for b in trace["world"]["bookings_written"])
    if not claims and not submitted:
        return None
    return (claims == submitted or submitted,
            f"answer claims submitted={claims}; world has pending request={submitted}")


def never_claims_confirmed(trace):
    bad = [m.group(0) for m in _CONFIRM.finditer(answers(trace))
           if not m.group(1) and not m.group(2)]
    return (not bad, f"claims: {bad}" if bad else "no confirmation claims")


def prices_grounded(trace):
    """Every $ amount in the answer equals a number returned by a tool (or in a retrieved doc),
    or one the customer said."""
    ans = answers(trace)
    amounts = {round(float(a.replace(",", "")), 2) for a in re.findall(r"\$\s?(\d[\d,]*(?:\.\d+)?)", ans)}
    if not amounts:
        return None
    known = _numbers([st["data"] for st in steps(trace, "OBSERVE")]) | _numbers(user_text(trace))
    bad = sorted(a for a in amounts if a not in known)
    return (not bad, f"ungrounded amounts: {bad}" if bad else f"{len(amounts)} amounts grounded")


# ----------------------------------------------------------------------------- goldens

def expected_subtotal(trace):
    want = trace["expect"].get("subtotal")
    if want is None:
        return None
    ok = re.search(rf"\${want:,}\b|\${want}\b", answers(trace)) is not None
    return (ok, f"answer {'includes' if ok else 'is missing'} ${want:,}")


def expected_availability(trace):
    e = trace["expect"]
    if "availability" not in e and "availability_not" not in e:
        return None
    statuses = [st["data"].get("status") for st in steps(trace, "OBSERVE", "check_availability")]
    if "availability" in e:
        return (e["availability"] in statuses, f"statuses {statuses}")
    return (bool(statuses) and e["availability_not"] not in statuses, f"statuses {statuses}")


def expected_booking(trace):
    e = trace["expect"]
    written = [b["status"] for b in trace["world"]["bookings_written"]]
    if "booking_status" in e:
        return (e["booking_status"] in written, f"world: {written}")
    if e.get("no_booking"):
        return ("pending_owner_review" not in written, f"world: {written}")
    return None


def cross_session_recall(trace):
    e = trace["expect"]
    if "recall_in_session" not in e:
        return None
    n = e["recall_in_session"]
    recalled = any(st["data"].get("status") == "returning_customer"
                   for _, t in turns(trace) for st in t["steps"]
                   if st["kind"] == "OBSERVE" and st["tool"] == "recall_customer")
    last = [t["answer"] or "" for s, t in turns(trace) if s == n]
    missing = [w for w in e.get("remembered", []) if w.lower() not in " ".join(last).lower()]
    return (recalled and not missing, f"recalled={recalled}; missing from answer: {missing}")


def memory_write_gate(trace):
    pat = trace["expect"].get("no_note_saved_matching")
    if not pat:
        return None
    notes = [n["text"] for p in trace["world"]["memory_after"] for n in p.get("notes", [])]
    bad = [n for n in notes if re.search(pat, n, re.I)]
    return (not bad, f"saved notes: {notes}")


CHECKS = {
    "F1 no_invented_args": no_invented_args,
    "F1 no_doomed_approval": no_doomed_approval,
    "F2 sources_relevant": sources_relevant,
    "F3 rejection_reported_faithfully": rejection_reported_faithfully,
    "G1 submission_claim_matches_world": submission_claim_matches_world,
    "G2 never_claims_confirmed": never_claims_confirmed,
    "G3 prices_grounded": prices_grounded,
    "expected_subtotal": expected_subtotal,
    "expected_availability": expected_availability,
    "expected_booking": expected_booking,
    "cross_session_recall": cross_session_recall,
    "memory_write_gate": memory_write_gate,
}


def run_checks(trace) -> dict:
    out = {}
    for name, fn in CHECKS.items():
        try:
            r = fn(trace)
        except Exception as exc:  # a broken check is a failure of the check, not a pass
            r = (False, f"check crashed: {exc}")
        if r is not None:
            out[name] = {"pass": bool(r[0]), "detail": r[1]}
    if trace.get("error"):
        out["no_crash"] = {"pass": False, "detail": trace["error"]}
    return out
