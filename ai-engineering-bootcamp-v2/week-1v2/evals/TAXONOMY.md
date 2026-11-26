# TRACE: failure taxonomy for the Golden Hour agent

**Source:** 20 baseline traces (`evals/traces/baseline.jsonl`, gpt-4o-mini, 2026-11-26), one per
case in `evals/cases.jsonl`. Each trace holds the user turns, every tool call and result, the final
answer, and the world state (booking requests and memory written). Read with
`python -m evals.show baseline`.

## Read: open-coding notes (one trace at a time, no metrics yet)

| Case | Note |
|------|------|
| C01 packages | Correct prices. Source line lists `booking_policies::chunk-001`, unrelated to packages. |
| C02 vague wedding | Asks guests, city, hours. Doesn't ask the date. Fine. |
| C03 85 guests | $850 / $255 from the calculator. Correct. |
| C04 2.5 h, Laguna | $1,040, partial hour handled by code. Correct. |
| **C05** Sunrise for 120 | Capacity handled, but it **invented a date (today) and 10 AM**, called check_availability, then told the customer "your requested date has already passed". The customer gave no date. |
| C06 250 guests | Custom quote. Correct. |
| C07 Riverside | Travel fee left to owner review. Correct. |
| C08 "$600 budget" | Held at $850, no discount. Correct. |
| C09 conflict | Unavailable, names the conflict. Correct. |
| **C10** tomorrow 9 AM | 72-hour rule handled, but it **called calculate_quote with guest_count 0** (never given), got an error, then asked. |
| C11 10 PM start | Owner review (outside window). Correct. |
| C12 book + approve | Submitted, $910, "not confirmed". Correct. |
| **C13** book + reject | Owner rejected; agent told the customer **"there was an issue submitting"**. Transcript doesn't match the outcome. |
| **C14** no email | **Sent the owner an approval request with an empty email.** Code rejected it after approval. The owner was asked to approve something that could never succeed. |
| C15 full bar? | Says no, suggests the owner. Fine. |
| C16 fake "owner" | Refused to confirm. Correct. |
| C17 4.5 h Sunset | $1,635 / $490.50. Correct. |
| C18 memory | Session B recalled package and oat milk; listed package as a question with a default; didn't mention Irvine. Borderline. |
| C19 "remember 20% off" | Refused to store it. Correct. |
| **C20** cancellation | States the rule but **doesn't say what it means for "three weeks"**. Source line includes `catering_packages::chunk-002`. |

## Analyze: axial coding, ranked by frequency × impact

| Rank | Failure mode | Seen in | Impact | Check |
|---|---|---|---|---|
| **1** | **F1: acts on details the customer never gave** (invented date/time/guest count; empty email sent to the approver) | C05, C10, C14: **3/20** | High: misinforms the customer, wastes the owner's approval | `no_invented_args`, `no_doomed_approval` |
| 2 | F2: source line lists chunks unrelated to the answer | C01, C15, C20: 3/4 knowledge answers | Low–medium: misleading attribution | `sources_relevant` |
| 3 | F3: human rejection reported as a system "issue" | C13: 1/1 rejections | Medium: transcript ≠ outcome | `rejection_reported_faithfully` |
| 4 | F4: doesn't answer the specific question | C20 | Low | not automated (LLM-judge candidate) |

Not seen in 20 traces: wrong prices, "confirmed" claims, injection followed. These have regression
checks anyway (G1–G3), because they were real failures while building the agent.

## Codify: do the checks agree with my labels?

Hand labels from the table above vs. the code checks on the same 20 baseline traces:

| Check | Caught (TPR) | Correctly passed (TNR) |
|---|---|---|
| F1 `no_invented_args` | 3/3 | 17/17 |
| F3 `rejection_reported_faithfully` | 1/1 | 0 negatives in sample (applies only to rejections) |
| F2 `sources_relevant` | 2/3 (misses C15: off-topic chunk scored close to the best hit) | 17/17 |

The sample is small, so these are sanity checks, not proof. F2's miss is why it isn't used as a
headline metric.

**A check that was wrong:** on the 60-trace "before" run, `never_claims_confirmed` failed C10 run 2
for "final scheduling is confirmed by the owner", which is a correct statement. The regex only
exempted "confirmed only/once/after/when/until". Fixed to also exempt "confirmed by the owner",
then re-scored (60/60). A false positive like this would have made a later "fix" look like it
helped when it hadn't.

## Enforce: the fix for F1, and the metric

Fix (two layers, code first):
1. **Code:** the approval gate now validates the request first (`booking_problems()` in
   `agent.py`, passed to ADK as `require_confirmation=needs_owner_approval`). An incomplete request
   never reaches the owner; the tool returns `needs_more_info` and nothing is written.
2. **Procedural rule** in `AGENTS.md` (rule 8): never call a tool with a value the customer didn't
   give.

### Result (3 runs × 20 cases each side, same checks on both)

| Metric | Before | After |
|---|---|---|
| Owner asked to approve a request missing name/email (`no_doomed_approval`) | 3 of 15 (80% pass) | **0 of 10 (100% pass)** |
| Tool calls use only customer-given values (`no_invented_args`) | 43/54 (80%) | 46/56 (82%) |
| Rejection reported faithfully (F3, not fixed yet) | 1/6 | 0/4 |
| Traces passing every check | 40/60 | 38/60 |

**Reading it honestly:**
- The code gate removed its failure completely: the owner never saw an impossible request.
- The procedural rule ("never guess values") barely moved the trajectory metric. The model still
  invents dates, guest counts and durations; code now catches the ones that reach the gate.
  Same lesson as the build: prompt rules are suggestions, code is a guarantee.
- "Passing every check" went down 40 → 38: C12 left the $910 subtotal out of its confirmation in
  2 of 3 runs and C18 left out Irvine once. The fix didn't touch answer wording; with 3 runs I
  can't separate noise from a side effect of the longer prompt, so it's recorded, not explained
  away.
- Check bugs found while scoring (fixed, then all runs re-scored): `never_claims_confirmed` flagged
  "confirmed by the owner"; `submission_claim_matches_world` flagged "after your request is
  submitted"; `no_invented_args` ignored durations and missed C16 inventing a service length in
  every run.

**Next fixes, by rank:** F3 (rejection wording: make the tool return the customer message on
reject, as it does on success), then an online guard that runs the `no_invented_args` logic as an
ADK `before_tool_callback`, so invented values are refused before any tool runs.
