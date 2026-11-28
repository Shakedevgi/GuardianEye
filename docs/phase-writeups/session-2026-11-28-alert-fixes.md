# Session write-up — the "still room" alert fixes: two witnesses, longer memory, one alert per hazard, no skip (2026-11-28)

**Branch:** `phase-8-ui-and-serving-hardening`, on top of commit `2892c13`. The
change set was uncommitted when this was written.

**Status: not a phase close.** This is Phase 8 hardening, the same family of
work as `session-2026-09-11-ui-and-alert-hardening.md`. Nothing here moves
Phase 8 to `[x]`. The new code has unit tests (146 cv, 26 server, 16
persistence, 26 ui, run by the main session, not by me) and **has not been
watched on the camera yet**.

## How this write-up was produced

I had no Bash this session, so I could not run anything. I read the actual
code and compared it with the decision-log entry "2026-11-28 — Alert fixes
from the 'still room' live run". I read in full or in the relevant part:
`cv/risk_engine.py` (the new constants, `QuietReference`, `HazardMap`
including `propose_named` and `apply_scan_candidates`, `touches_frame_edge`,
`AlertManager.update_proximity`, `draw_debug_ids`, and the part of `main()`
that wires them), the new tests at the end of `cv/test_risk_engine.py`,
`backend/API.md`, `backend/server.py`'s review routes, `ui/views/review.py`,
`start.sh`, `CLAUDE.md`, `PHASE_PLAN.md`, `docs/unsolved-gaps.md`, and
`backend/persistence.py`'s event insert. I counted `def test_` lines to match
the quoted test counts (they match), but I did not run the tests. I did not
see either screen recording or `realarm.log`; what they showed is taken from
the decision log. The log says the recordings were removed from the Desktop,
so nobody can re-check them now.

## 1. What went wrong, in plain language

The camera was pointed at a room where nothing was changing, and the app kept
announcing "New object detected".

**Plain version.** Every ~5 seconds the system takes a "scan": it draws a box
around every spot on the floor that looks occupied. The scan is imperfect: in
a perfectly still room it sees a spot one time and misses it the next. The old
rule said "if a spot hasn't shown up in the last 2 scans (about 10 seconds),
forget it." So a spot got forgotten, then seen again, and the system thought
"I've never seen this before: something arrived!" and alerted. The fix from
2026-08-30 only protected spots the parent had already judged (confirmed or
dismissed). Spots still waiting for review were not protected, and pressing
Skip had left all 12 of them in exactly that unprotected state.

Four other things showed up in the same recordings:
- One person walking in produced several proximity alerts. The tracker gave
  the same person new numbers (#1, #2, #3, #6) and the alert system treated
  each number as a new person.
- A wooden cabinet that YOLO sometimes called "refrigerator" alerted as new
  each time YOLO changed its mind.
- Spots touching the edge of the picture flickered the most.
- Two TV remotes on the floor got no box at all. A test on one frame showed
  the scan found them but a size limit threw them out.

## 2. What was built (technical, then plain)

| Change | Technical | Plain version |
|---|---|---|
| **Two witnesses** | `QuietReference` stores a picture of the room from the last "quiet" moment (nobody tracked for `QUIET_SECONDS_REQUIRED` = 3 s). A scan spot that is new to the map only becomes "provisional" and then "arrived" if `region_change_frac` says at least `ARRIVAL_CHANGE_FRAC` = 15% of its pixels differ from that picture. No picture yet means "treat as changed", the old behaviour. | To say "something arrived", the system now needs two independent signs. The scan says "there's a spot here", and the pixels say "that patch of floor looks different from how it looked when nobody was around". A flicker has the first sign without the second, so it stays quiet. A shadow has the second without the first (the scan doesn't box shadows), so it stays quiet too. A dropped coin has both. |
| **Protected reference** | `QuietReference.update(frame, protected_bboxes)` keeps the old pixels under every spot in `HazardMap.provisional_bboxes()` (seen once, awaiting a second sighting). `main()` refreshes after the comparison, only when `room_is_quiet`. | The "normal room" picture is refreshed every quiet scan, but not under an object that's still being double-checked, otherwise the picture would learn the coin as "normal". |
| **Longer memory + restore** | `UNREVIEWED_ABSENT_SCANS_REQUIRED` = 12 (~1 min). Removed entries go to `HazardMap._forgotten` (max 200). `apply_scan_candidates` puts one back, same id and state, if a candidate matches it and the pixels are unchanged (`ScanDiffResult.restored`). Pending restored entries rejoin the review queue silently (`main()`). | A spot that goes missing is remembered for a minute instead of 10 seconds. If it comes back looking the same it's the same object, with the same parent decision, and no alert. |
| **Named objects** | `propose_named(..., frame=, quiet_ref=)`: a fridge/oven/microwave/socket seen for the first time mid-session in an unchanged spot joins as first-scan (blue, no alert). | If YOLO only now notices a cabinet that was always there, that's not an arrival. |
| **One alert event per hazard** | `AlertManager._proximity_events` is keyed by hazard id; `update_proximity` picks the closest zone per hazard and records the latest person id. | The alert follows the hazard, not the person's tracker number, so renumbering can't open a second alert for the same walk-in. |
| **No skip** | Removed from the `s` key, `ReviewQueue.skip_remaining`, `POST /review/skip` (server, API.md), and the UI's "Skip all for now" button and client call. New tests assert the route and method are gone. | A parent answers "hazard" or "not a hazard", nothing else. Skip emptied the review queue, which is how the unprotected spots arose. |
| **Edges** | `touches_frame_edge` with `SCAN_EDGE_MARGIN_FRAC` = 0.01, applied in `generate_scan_candidates`. | Boxes cut off by the picture border are ignored. |
| **Bigger spots** | `SCAN_MAX_AREA_FRAC` = 0.05 for the live scan (the research tool keeps 0.01). | The remotes were 1.2% and 1.8% of the frame and the old limit was 1%. |
| **Debug ids** | `draw_debug_ids` writes `#id` on every entry in the local OpenCV window only. | Developer aid so a log line like `entry #18` can be matched to a box on screen. |
| **Unbuffered logs** | `start.sh` exports `PYTHONUNBUFFERED=1`. | The first run lost its `ALERT:` lines because piped output was held in a buffer. |

## 3. Audit: does the code do what the log says?

**Verified by reading the code (each matches the decision-log entry):** all
constants and their values; `QuietReference`; `provisional_bboxes()`; the
gate in `apply_scan_candidates`; `restored`; `propose_named`'s gate;
`touches_frame_edge` used in `generate_scan_candidates`; hazard-keyed
`update_proximity` (with new tests for renumbering and two people); skip gone
from cv, server, API.md and ui (the only remaining hits are historical
mentions and a test that asserts the route is gone); `start.sh`.

**The four questions you asked to be checked hard:**

1. **Can the quiet reference absorb a newly dropped object before it
   alerts? Yes, in one way.** The protection works if the object is seen on
   two scans in a row. If the scan misses it on the second scan, the
   provisional list is replaced (`self._provisional = new_provisional`,
   `cv/risk_engine.py` ~1379), the next quiet refresh copies the object into
   the reference (`main()` ~3140), and it reads "unchanged" from then on. It
   never arrives, and with no map entry it also never gets an approach
   alert. The same happens if the scan misses it on the first quiet scan
   after it is dropped. Before today a missed scan only delayed the alert by
   one scan. This is the main finding (see section 4).
2. **Does restoring a forgotten DISMISSED entry still let the fingerprint
   re-raise work? Yes.** Forgetting and restoring only reset `absent_scans`
   and the bbox; `fingerprint` and `fingerprint_bbox` are never cleared, so
   the next scan runs the same two-consecutive-scans comparison. It is a
   useful safety net: a different object sitting in a restored dismissed spot
   is caught by the fingerprint check. Two small caveats: no test checks
   this (`test_restored_spot_keeps_the_parents_decision` checks only the
   state), and `changed_scans` is carried over rather than reset.
3. **Do first-scan spots still get promoted with the gate on? Yes**, via the
   `match.is_first_scan` bypass (~line 1358), pinned by
   `test_first_scan_spots_are_promoted_without_the_pixel_check`. The catch is
   the flip side: a real, pre-existing object the scan missed in the single
   first scan is never promoted at all (section 4, item 2).
4. **Is the debug-id drawing off the served frame? Yes**, and structurally.
   `draw_debug_ids` is called at ~3292, after `rolling_buffer.append` (which
   produces the JPEG), after `shared.publish(...)`, and after the clip tail
   frame is added. The only test is "the picture changed", so the guarantee
   rests on call order, not on a test. This is the same position-based
   guarantee Phase 7 already relied on.

**Skip references still in the repo.** No live code. `PHASE_PLAN.md` had
four historical mentions; I added "removed 2026-11-28" notes to each. Earlier
write-ups and the three Phase 8 design mock-ups still show a skip button;
they record what was true then and I left them.

## 4. Findings

| # | Severity | Finding | Where |
|---|---|---|---|
| 1 | Medium-high (safety) | A missed second sighting lets the reference swallow a real object permanently (no arrival, no approach alert). | `cv/risk_engine.py` ~1348-1379, `main()` ~3140 |
| 2 | Medium | Outside scan #0, a scan spot with unchanged pixels that is not a forgotten entry is dropped, not proposed. A real object missed by the first scan never reaches review, while a named fridge in the same situation joins as blue. The decision log states the benefit but not this cost. | ~1358-1373 |
| 3 | Low-medium | The pixel check is grayscale (blur, then 25 grey-level threshold). Objects close in brightness to the floor (white on white) can read "unchanged". | `measure_change_detection.py:453-460` |
| 4 | Low | The reference never refreshes while someone is in frame. A child playing for a long stretch, plus slow lighting drift, brings back false "changed" readings. Matters for Phase 9's long run. | `main()` ~3086, 3140 |
| 5 | Low | `SCAN_CONSECUTIVE_SCANS_REQUIRED` no longer controls anything (only comments and one test reference it), yet its comments say it governs removal. The "two sightings" rule is hard-coded. A person-occlusion test loops 4 scans and calls it "the exact absence budget" (now 12), so its `removed == []` check no longer discriminates; its `absent_scans == 0` check still does. | ~307-313, 887, 922; test ~466 |
| 6 | Low | Stale wording: `h/n/s` in comments and in the `--help` description string, and "(person, hazard) pair" in `AlertEvent`/`AlertManager` comments. | ~527, 2443, 2721, 2778, 2995; 549, 570, 1582, 1806 |
| 7 | Info | Restoring a forgotten entry by position only; the dismissed-entry fingerprint backstop covers swaps, confirmed and pending entries do not have one. Fine for confirmed (stays an alert). | ~1362-1372 |

None of findings 1-3 is a bug in the sense of "code does something other than
what was written". They are design consequences of the gate that the plan did
not weigh. Findings 1 and 2 are the kind of thing CLAUDE.md decision 3 already
warns about: "over-flagging is acceptable by design". The gate turns some
over-flagging into under-flagging.

**Plain version of 1-3.** The change makes the system calmer by demanding
two signs before shouting "new object". The cost is that if one of the two
signs is missed at the wrong moment, the system doesn't shout late, it
shouts never. For an alarm whose job is catching a knife on the floor, "never"
is the more dangerous mistake, so these are the first things to look at in
the next live run. The change also prints `change_frac=` for every gated spot,
which is exactly the data needed to judge them.

**Honest limits of this audit.** I could not run the tests, so "146 passing"
is the main session's statement, not mine. I verified the counts of test
functions only. I also did not see the offline FastSAM measurement (areas
0.0116 and 0.0179, extent 0.43) the decision log cites; the log itself
flags that it came from one re-scaled screen-recording frame, not the camera's
own image. `ARRIVAL_CHANGE_FRAC` and `QUIET_SECONDS_REQUIRED` are unmeasured
first guesses, as the code comments say.

## 5. Docs changed in this pass

- `docs/unsolved-gaps.md`: item 1's keying claim was stale (now says fixed in
  code, not watched live, recordings gone), new item 12 for findings 1-3.
- `backend/API.md`: the "person id churn" note under `/events` was stale.
- `PHASE_PLAN.md`: Phase 8's "CRITICAL, UNSOLVED" bullet now says "solved on
  trial, not closed" (matches Shaked's call); Phase 6 amendment; skip notes
  in Phases 4 and 7.
- `docs/decision-log.md`: audit entry appended.
- `docs/agent-workflow-notes.md`: Entry 11 (below).

CLAUDE.md was not edited by me. The decision 3 paragraph and the "Team
structure" section were checked against the log and match it. One small
tension left for you: decision 3 still lists "a known spot missing from the
new list means something was removed, clear it" as a plain fact, while the
new paragraph says spots are remembered ~1 min (unreviewed) or ~5 min
(judged) before clearing. Both are true (that is the full rule), but a
reader of the first bullet alone gets the old picture.

## 6. The multi-agent workflow thread

**What was different today.** For every previous phase, implementation was
delegated to a cv, backend or ui agent and docs-agent audited afterwards.
This session the main session did the implementation itself, across `cv/`,
`backend/` and `ui/`, after Shaked and Yahli approved a plan. docs-agent
(me) was used only for independent review and write-up. Shaked then decided
the cv/backend/ui agents become optional (CLAUDE.md "Team structure",
decision log entry "Subagents become optional; docs-agent stays"), and the
approval rule for changing a CLAUDE.md decision became "plan + go-ahead from
either Shaked or Yahli".

**Why that was a good call here, from the evidence.**
- The work started from video evidence read second by second against a
  counter on screen, then a log, then an offline test on a recording frame.
  That context lives in the main session. A fresh cv-agent would have had to
  rebuild all of it from a briefing, and earlier entries in the workflow
  notes (Entries 9 and 10) show briefings are exactly where stale claims
  creep in.
- The change touches three layers (cv, backend, ui) for one idea (remove
  skip) and two ideas in one file (gate + alert keying). Splitting would
  have meant a pinned interface and a merge step for changes that took one
  author a few lines each.
- It followed from this project's own record: Phase 7's parallel run worked
  because the interface was pinned in advance. Here there was no interface to
  pin, only a debugging trail.

**What it cost, and why docs-agent still earned its place.** The one finding
that matters most (finding 1) comes from a sentence the author wrote in good
faith ("a just-dropped object can't be absorbed before it's confirmed") and
was true for the case the author had in mind (two clean sightings). A second
reader who did not write the code asked "what if the second sighting never
comes?" and found the answer by reading `self._provisional = new_provisional`.
That is the pattern the team's own notes keep recording: the author verifies
what they thought of; the reviewer checks what they didn't. The decision to
keep docs-agent is the one part of the workflow with consistent evidence
behind it across the entries in `docs/agent-workflow-notes.md`.

**A thing this session did well.** The change was planned, approved by both
students, then built; the decision log entry says so. And the fix did not
claim to be live-verified: "**Not verified live yet.**" is stated in the
entry, and `unsolved-gaps.md` item 1 is "solved on trial" rather than closed.
That honesty is what made the audit possible: there was a clear claim to check.

**What I would tell another student team.**
- An agent costs you the time to hand it the context it doesn't have, so it
  pays off when the task is self-contained. Work with a pinned interface
  (Phase 7) is where parallel agents paid off. A debugging trail that lives in
  one conversation is where they don't.
- Whoever writes the code should not be the only reader. Keep one independent
  reviewer, and give it the claims to check, not just the diff.
- "Make it quieter" fixes need a matching question: what does it now do when
  the evidence it relies on is missing? Both of today's top findings are the
  answer to that question for a gate.
- Delete the evidence only after writing down what it showed. The recordings
  were removed; the decision log's numbers are now the only record.

## 7. Questions to check you could explain this unprompted

1. In one sentence each: what are the "two witnesses", and why does neither
   work alone? (Hint: one fails on a flicker, the other on a shadow.)
2. A coin is dropped on the floor. The scan sees it once, then misses it on
   the next scan. What does the system do, and why is that worse than before
   today's change? How would you change the code, and what would that cost?
3. Why does `QuietReference.update` skip the "provisional" regions? What
   problem does that solve, and which case does it fail to cover?
4. Why was Skip dangerous, in terms of the 2026-08-30 fix (judged vs
   unreviewed spots)? What exactly did the 12 unreviewed spots lose?
5. A forgotten dismissed spot comes back. Which two things keep it from
   re-alerting, and which one still protects you if a different object has
   been put there?
6. For the paper: why was this session done without cv/backend/ui agents,
   and what is the evidence that keeping docs-agent was still worth it?
