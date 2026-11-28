"""
risk_engine.py - Phase 4 main script: live risk overlay on the camera feed.

Implements CLAUDE.md's two always-on layers plus the object-review workflow
decisions 3/4/7 describe (rewritten 2026-08-13 - see docs/decision-log.md,
"Scope reset", for why this file looks the way it does and what it replaced;
this docstring describes current behaviour only):

  A camera detects objects. A human classifies which are dangerous. The
  system detects new objects appearing after that. It alerts.

Concretely:

  Layer A - hazard map (HazardMap below). In-memory only, empty at the start
  of every run (CLAUDE.md decision 3 - no persistence between sessions). Two
  detectors feed it, and NEITHER is allowed to add a hazard on its own -
  every detection becomes a HazardEntry in PENDING state, awaiting a human
  decision (CLAUDE.md decision 7: "nothing auto-adds a hazard; every detector
  proposes, the parent disposes"):

    - The per-frame pass: the same single YOLO26 inference this file already
      runs for `person` also yields `oven`/`microwave`/`refrigerator` at no
      extra cost (CLAUDE.md decision 2). A second, cadenced, open-vocabulary
      pass adds `wall_socket` the same way, since a socket is flush with a
      wall and therefore invisible to the surface scan below. Both are
      matched against existing entries by position (find_match) so the same
      physical fridge doesn't spawn a new entry every frame.
    - The periodic scan: every `--scan-interval` seconds (a few, by default -
      this is Layer A, not latency-critical), a class-agnostic segmentation
      pass (FastSAM, via measure_segmentation.py, imported not reimplemented)
      lists occupied spots on reachable surfaces. Comparing that list against
      what is already known is Layer A's entire "detect new" mechanism
      (CLAUDE.md decision 3):
        - a spot with no match in the map -> something arrived
        - a known spot with no match in the new scan -> something was
          removed, and it clears
        - everything else -> unchanged, stay quiet
      A spot must appear in two CONSECUTIVE scans before it counts as
      "arrived," and a known spot must be absent from two consecutive scans
      before it's cleared - guards against a single noisy scan reading as
      churn (see HazardMap.apply_scan_candidates and _Provisional below).

  Three states a HazardEntry can be in (CLAUDE.md decision 7's rule replaced
  five source-specific hazard categories with this one):
    - PENDING   - proposed by a detector, no human judgment yet.
    - CONFIRMED - a human pressed 'h'. This is a hazard.
    - DISMISSED - a human pressed 'n'. Not a hazard, remembered - but a
      dismissal is re-raised (back to PENDING) if that exact spot reads as
      materially changed (region_change_frac, imported from
      measure_change_detection.py) for DISMISS_REAPPEAR_CONSECUTIVE_SCANS_
      REQUIRED scans IN A ROW, per Shaked's "better safe than sorry" ruling:
      a real hazard placed where something harmless was dismissed must not
      silently inherit that dismissal. The consecutive-scan requirement
      (added 2026-08-26) is a jitter guard on the re-raise trigger itself,
      not a loosening of it - see DISMISS_REAPPEAR_CONSECUTIVE_SCANS_
      REQUIRED's comment for why a single noisy scan was forcing a fresh
      dismiss every scan cycle for at least one visually ambiguous object.

  Every HazardEntry also carries `is_first_scan`: True if it was proposed
  before the very first periodic scan finished looking at the room (i.e. it
  is part of the room's starting state, reviewed with a human presumably
  still standing in front of the camera), False if it showed up later.

  Layer B - proximity scoring (score_frame, PersonTracker, unchanged in
  spirit since Phase 4 Slice 1): for every tracked person, bbox-center
  Euclidean distance to every ALERT-ELIGIBLE hazard-map entry, normalized by
  frame diagonal (CLAUDE.md decision 5 - resolution-independent, not real-
  world distance - no depth sensing, no calibration ritual, a deliberate,
  documented approximation), smoothed over a rolling window per (person,
  hazard) pair. Which entries are alert-eligible is CLAUDE.md decision 4's
  table, implemented directly in hazard_alerts_on_approach():

      state                              | alerts on approach?
      -----------------------------------|--------------------
      CONFIRMED                          | yes
      PENDING, arrived after first scan  | yes - unreviewed means unknown,
                                          |   and unknown is treated as
                                          |   dangerous
      PENDING, from the first scan       | no - this is the room's normal
                                          |   state with a human present
                                          |   reviewing it
      DISMISSED                          | no

  A newly arrived object (not from the first scan) also raises an alert the
  moment it's noticed, not only on approach (CLAUDE.md decision 4) - the
  parent should not have to be watching the screen to learn something showed
  up. See ALERT_BANNER_SECONDS and main()'s scan/propose call sites.

  The human review queue (ReviewQueue below) is a live FIFO of PENDING
  entries awaiting an 'h'/'n' decision, drawn one at a time on the live feed
  ('h' = confirm hazard, 'n' = not a hazard; there is no skip since
  2026-11-28 - a parent answers one or the other). It receives new items
  continuously from either detector, for as long as the camera runs - there
  is no separate "setup phase" that ends (CLAUDE.md decision 3).

Usage:
    python risk_engine.py                                # default index, mps, yolo26l
    python risk_engine.py --name Arducam
    python risk_engine.py --seed-hazard 200,400,300,200,test_stove
    python risk_engine.py --scan-interval 4               # faster room re-scan
    python risk_engine.py --disable-socket-detect          # skip the wall-socket pass
    python risk_engine.py --disable-scan                   # skip the periodic room scan
                                                            # (named-class detection only)
    python risk_engine.py --disable-audio                   # visual alerts + clips, no sound

Phase 5 adds the alert lifecycle, rolling video buffer, saved clips, and
voice-clip playback (CLAUDE.md decision 6; PHASE_PLAN.md Phase 5) on top of
everything above, unchanged. See AlertManager's docstring for the full
design (an AlertEvent replaces the old single overwritable alert-banner
slot, with real identity, exit-hysteresis cooldown measured against a real
recording, and per-hazard dedup); RollingBuffer/ClipRecorder for
the JPEG-buffered, background-thread-written clip mechanism; AudioPlayer for
the non-blocking `afplay` playback of the three pre-recorded voice clips in
--audio-dir (default: cv/audio/hazard_detected.wav / baby_getting_close.wav
/ immediate_danger.wav - missing files log a warning once and are skipped,
not a hard failure). Saved clips land in --clips-dir (default:
cv/clips/pending/) as one file per critical (red) alert event; keep/discard
and auto-delete of undecided clips are explicitly Phase 6's job, not this
one's.

--seed-hazard is repeatable, takes pixel coordinates of the ACTUAL capture
resolution (not display resolution), and is added directly as a CONFIRMED
hazard - it exists purely for deterministic testing of Layer B's zone
escalation without needing a real hazard in frame. x,y is the top-left
corner, w,h is the box's width/height; label is free text (everything after
the fourth comma, so a label can't itself contain a comma).

Keys (window must be focused):
    q   quit
    h   confirm the entry currently at the front of the review queue as a
        hazard (state -> CONFIRMED)
    n   dismiss it - "not a hazard" (state -> DISMISSED; re-raised later if
        that spot's appearance changes materially)
    s   clear everything currently queued for review without deciding (they
        stay PENDING and keep alerting per the table above if they arrived
        after the first scan) - future arrivals still get queued normally
"""

import argparse
import math
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

# Must be set before torch is imported anywhere (including transitively via
# ultralytics) - see detect_stream.py's identical comment.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np

# Phase 6: backend/ is a sibling of cv/, not a subpackage of it (see
# docs/decision-log.md, 2026-08-28 Phase 6 kickoff - backend-agent owns
# "SQLite schema and queries" as its own domain). Added to sys.path
# explicitly (rather than relying on CWD, which changes depending on
# whether this script is launched from cv/ or the repo root) so `import
# persistence` below resolves regardless of launch directory, matching this
# file's own flat-module imports (camera, detect_stream, etc.) rather than a
# package-relative import.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from persistence import (  # noqa: E402
    EventWriter,
    insert_pending_clip,
    now_iso,
    sweep_expired_clips,
    update_clip_write_result,
)
from db import DEFAULT_DB_PATH, init_db  # noqa: E402

from camera import (
    DEFAULT_CAMERA_INDEX,
    CameraCapture,
    CameraSelectionError,
    startup_failure_message,
)
from detect_stream import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IMGSZ,
    DEFAULT_MODEL,
    FPS_SMOOTHING_ALPHA,
    OVERLAY_COLOR,
    OVERLAY_OUTLINE,
    draw_overlay_line,
    load_model,
    prepare_for_display,
    resolve_device,
)

# Wall-socket open-vocabulary detection - reused, not reimplemented (see
# measure_openvocab.py's own docstring for the YOLOWorld/YOLOE set_classes()
# binding this wraps).
from measure_openvocab import load_open_vocab_model

# Only region_change_frac survives from measure_change_detection.py - it is
# reused here for the dismissal re-raise check (Step 4: does a dismissed
# spot look materially different now?), not for the frame-to-frame change
# detector this module used to run live. That detector (and the rest of this
# module's live wiring) is gone from the live pipeline as of the 2026-08-13
# scope reset - docs/decision-log.md has the full reasoning. The offline
# measurement script itself (cv/measure_change_detection.py) is kept intact
# as a research artifact.
from measure_change_detection import region_change_frac
# Same blur and grey-level step region_change_frac uses, so QuietReference's
# "absorb small changes, keep big ones" agrees with what counts as changed.
from measure_change_detection import BLUR_KERNEL as CHANGE_BLUR_KERNEL
from measure_change_detection import DIFF_THRESHOLD as CHANGE_DIFF_THRESHOLD

# Class-agnostic segmentation candidate generation for the periodic room
# scan - reused from measure_segmentation.py as tuned there, EXCEPT the
# largest-spot limit: see SCAN_MAX_AREA_FRAC (2026-11-28).
# `--min-aspect-ratio` is deliberately never enabled - Phase 3 measured it
# costing 46-50% of recall on elongated true positives (knives/scissors),
# this project's own most safety-critical shape.
from ultralytics import FastSAM
from measure_segmentation import (
    DEFAULT_SEG_IMGSZ,
    DEFAULT_SEG_MODEL,
    MIN_AREA_FRAC,
    MIN_EXTENT,
    PERSON_OVERLAP_THRESHOLD,
    apply_filter as seg_apply_filter,
    load_weights as load_seg_weights,
    overlap_frac_of_a,
    segment_frame,
)

WINDOW_NAME = "GuardianEye - risk engine"

# --- Layer A/B tuning constants -------------------------------------------

# Hazard-map matching: an incoming detection updates an existing entry
# instead of spawning a new one if it clears EITHER threshold - high IoU
# (same box, roughly), or a close center even if the box size changed a bit
# frame to frame (partial occlusion, angle change). Matching is scoped to a
# candidate pool the caller chooses (same label for named-class entries;
# same origin for scan entries - see find_match's `label` parameter and
# HazardMap below) so, e.g., an oven detection can never merge into a
# refrigerator entry just because they happen to be adjacent.
HAZARD_MATCH_IOU_THRESHOLD = 0.3
HAZARD_MATCH_CENTER_DIST_FRAC = 0.08

# A real hazard's detected box can shift, shrink, or move off-center from
# one detection to the next - a fixed appliance doesn't move, but the
# CAMERA's view of it does. Two call sites, two different justifications for
# using this wider pair (Shaked, 2026-09-12, live evidence both times):
#
# - HazardMap.propose_named() uses this UNCONDITIONALLY, not gated on a
#   person at all - a refrigerator entry already discovered got a fresh
#   "hazard detected" TWICE within the first couple of seconds of a
#   session, before any person could plausibly explain it. Ordinary
#   detection jitter, not occlusion. Safe to widen unconditionally there
#   because that label set is small, curated, and each label names
#   something large, static, and effectively singular in a real home
#   (decision 7) - a duplicate alert for a known fridge is worse than the
#   (still unlikely, given the tolerance requires real overlap or a close
#   center) risk of merging two separate same-labeled appliances.
# - HazardMap.apply_scan_candidates()'s matching loop uses this ONLY as a
#   retry, ONLY when person_occludes() independently confirms a person is
#   right where the mismatch happened - scan-origin candidates are
#   arbitrary, potentially numerous small objects, where loosening matching
#   in general would risk merging two real, separate ones; loosening it
#   only when a person explains the apparent drift does not carry that risk.
#
# Unmeasured first guesses, like the thresholds above were.
OCCLUDED_MATCH_IOU_THRESHOLD = 0.1
OCCLUDED_MATCH_CENTER_DIST_FRAC = 0.2

# Two overlapping segmentation candidates from the SAME scan pass, above
# this IoU, are treated as one physical object and deduplicated before
# anything is queued for review (Step 3's "duplicate-candidate bug" fix) -
# looser than HAZARD_MATCH_IOU_THRESHOLD on purpose: two boxes from one
# segmentation pass describing the same object can disagree on exact edges
# more than two independent detections of an already-tracked entry would.
SCAN_DUPLICATE_IOU_THRESHOLD = 0.4

# A dismissed spot is a re-raise CANDIDATE once a later scan finds it changed
# by more than this fraction of pixels (region_change_frac, imported from
# measure_change_detection.py). Deliberately LOWER (more sensitive) than
# that module's own STABILITY_MAX_CHANGE_FRAC (0.3, tuned to ask "did this
# stay the same" when CONFIRMING persistence) - here the goal is the
# opposite: erring toward re-asking rather than missing a hazard placed
# where something harmless was previously dismissed (Shaked, 2026-08-13:
# "keep it as double and even triple mark - better safe than sorry"). This
# sensitivity is deliberately UNCHANGED as of 2026-08-26 - live testing
# confirmed it's sensitive enough to false-trigger on scan-to-scan noise for
# at least one visually ambiguous object (see
# DISMISS_REAPPEAR_CONSECUTIVE_SCANS_REQUIRED below, which is the fix that
# was applied instead of loosening this threshold), not that it's wrong.
DISMISS_REAPPEAR_CHANGE_FRAC = 0.15

# A single scan crossing DISMISS_REAPPEAR_CHANGE_FRAC is no longer enough to
# re-raise a dismissed entry on its own - it must read as changed this many
# CONSECUTIVE scans in a row (reset to 0 the instant a scan reads
# unchanged). Added 2026-08-26 after a live test: one ambiguous object kept
# tripping the single-scan check on noise alone (lighting, a shifted
# segmentation box, JPEG artifacts - nothing about the physical spot
# actually changed), forcing a fresh dismiss every ~5s scan cycle. This is
# the SAME jitter-guard shape as SCAN_CONSECUTIVE_SCANS_REQUIRED below,
# applied to the re-raise path instead of the arrival path - deliberately
# reusing a proven mechanism rather than loosening DISMISS_REAPPEAR_
# CHANGE_FRAC itself, which would also make a genuinely smaller real hazard
# swap easier to miss. Cost: a REAL hazard swapped into a dismissed spot
# now takes one extra scan cycle (~5s) to be caught, since it must persist
# across two scans instead of one - a deliberate, named tradeoff, not an
# oversight.
DISMISS_REAPPEAR_CONSECUTIVE_SCANS_REQUIRED = 2

# Historical: a scan-origin spot must appear in this many CONSECUTIVE scans
# before it's added to the map as "arrived". 2 is the smallest value that is
# a guard at all. NOTE (2026-11-28): this constant no longer drives code -
# the two-sightings rule is structural in apply_scan_candidates (provisional
# then promoted), and removal now uses UNREVIEWED_ABSENT_SCANS_REQUIRED /
# JUDGED_ABSENT_SCANS_REQUIRED. Kept as the documented reference value.
# Not measured against real scan-to-scan jitter yet (no camera in this
# session) - see the report for what that means is still unverified.
SCAN_CONSECUTIVE_SCANS_REQUIRED = 2

# How many consecutive missed scans it takes to forget a spot the PARENT HAS
# ALREADY JUDGED (confirmed or dismissed), as opposed to one still awaiting
# review. Deliberately far larger than SCAN_CONSECUTIVE_SCANS_REQUIRED.
#
# WHY THIS EXISTS (Shaked, live, 2026-08-30 - "the re-hazard detected 100
# times in the same spot error is back"). Before this constant, EVERY
# scan-origin entry expired after 2 missed scans regardless of state. So a
# confirmed or dismissed spot the segmenter simply failed to return a box for
# twice in a row - routine for a class-agnostic segmenter on anything
# low-contrast, thin or oddly lit - was DELETED, taking the parent's decision
# with it. The next time that spot was seen it came back through the
# provisional/arrived path as a BRAND NEW pending entry, which by CLAUDE.md
# decision 4 alerts on appearance AND on approach. At a 5s scan cadence that
# is a full re-alert every ~20s, forever, with nothing in the room having
# changed. Reproduced in isolation for BOTH confirm and dismiss before
# changing anything.
#
# Note this bypassed the 2026-08-26 dismissal-fingerprint work entirely:
# fingerprint_changed() only runs when a candidate MATCHES an existing
# dismissed entry, and here there was no entry left to match.
#
# The asymmetry is the point: a detection is cheap and repeatable, a parent's
# decision is expensive and must not be silently discarded. 60 scans at the
# 5s default cadence is ~5 minutes of continuous absence - long enough that
# intermittent segmenter misses can never accumulate to it, short enough that
# an object genuinely carried out of the room still leaves the map rather
# than haunting an empty spot forever (which is why option A, "judged spots
# never expire", was offered and NOT chosen - Shaked, 2026-08-30).
JUDGED_ABSENT_SCANS_REQUIRED = 60

# How many consecutive missed scans it takes to forget a spot still AWAITING
# review (blue first-scan or orange NEW). Raised from
# SCAN_CONSECUTIVE_SCANS_REQUIRED (2, ~10s) on 2026-11-28 after a 2-minute
# live run of a completely still room: the blue count fell 12 -> 7 while
# fresh "New object detected" alerts kept firing, because each spot the
# segmenter missed twice was forgotten and then re-discovered as brand new.
# The 2026-08-30 fix above (JUDGED_ABSENT_SCANS_REQUIRED) only protected
# spots the parent had already ruled on. 12 scans is ~1 minute at the 5s
# default cadence. Forgetting slowly is the safe direction: the worst case
# is a removed object's box lingering a minute, not a hazard going quiet.
UNREVIEWED_ABSENT_SCANS_REQUIRED = 12

# --- "Two witnesses" for new-object arrivals (2026-11-28) ------------------
#
# Shaked's requirement: "if nothing is clearly added to the area, it won't
# alarm." A room-scan box that isn't in the map is no longer enough on its own
# to raise "New object detected". The PIXELS in that spot must also have
# changed compared to a reference picture of the room taken at the last quiet
# moment (nobody in frame). The two checks fail in different situations:
# - The scan alone flickers: it misses a still object one scan and finds it
#   again the next. Pixels unchanged -> silenced.
# - Pixels alone react to shadows and exposure (why live pixel differencing
#   was removed on 2026-08-13). A shadow isn't an object, so the scan doesn't
#   propose it -> silenced.
# A coin or knife really dropped on the floor trips both -> alert.
#
# Also used for the named detectors (fridge/oven/microwave/socket): a named
# object first detected mid-session whose pixels didn't change was there all
# along (YOLO only now got a confident read), so it joins the map as part of
# the room's starting state (blue, no alert) instead of as a NEW arrival.
#
# Unmeasured first guess. Same scale as DISMISS_REAPPEAR_CHANGE_FRAC (the
# fraction of pixels inside the box that changed, via region_change_frac).
# The value is printed for every gated candidate ("[arrival] ...") so the
# next live run shows real numbers to tune against.
ARRIVAL_CHANGE_FRAC = 0.15

# How long nobody may be tracked before the frame counts as "quiet" and can
# become the new reference picture. Longer than PERSON_STALE_SECONDS (1.0s)
# so a person YOLO missed for a frame or two never gets baked into the
# reference.
QUIET_SECONDS_REQUIRED = 3.0

# If at least this fraction of the whole frame changed by a big step since
# the last reference, QuietReference treats it as a lighting event (lamp,
# sun) and absorbs everything, instead of keeping the old pixels as "maybe an
# object". Unmeasured first guess.
REFERENCE_GLOBAL_CHANGE_FRAC = 0.25

# Scan candidates whose box comes within this fraction of the frame size of
# any picture edge are ignored (2026-11-28). An object cut off by the frame
# border is segmented differently every scan, and the live run showed those
# spots flickering in and out the most. Named detections are not affected.
SCAN_EDGE_MARGIN_FRAC = 0.01

# The live room scan's largest allowed spot, as a fraction of the frame
# (2026-11-28). measure_segmentation.py's MAX_AREA_FRAC (0.01) was tightened
# from 0.05 on 2026-08-12 to cut how many boxes a parent had to review, at a
# different camera distance. In the 2026-11-28 live run, with the camera low
# and close to the floor, both TV remotes on the floor WERE segmented but
# dropped for being too big: 0.0116 and 0.0179 of the frame (measured offline
# on a frame from that run's recording). The shape wasn't the problem: the
# diagonal remote's extent was 0.43, above MIN_EXTENT 0.35. Back to the
# original 0.05. The cost is more blue boxes at startup; with the two-witness
# gate, those can no longer turn into false "new object" alerts.
SCAN_MAX_AREA_FRAC = 0.05

# If tracked people cover more than this fraction of the frame when a scan
# is due, the scan is deferred to the next cadence tick instead of run this
# tick. Reasoning: person-overlap suppression (reused from
# measure_segmentation.py's own apply_filter) already drops segments
# overlapping a person, but if a person fills most of the frame there is
# too little of the room actually visible for "removed" to mean anything -
# without this guard, a person standing in front of most of a shelf could
# read as several hazards disappearing at once. A first-guess threshold,
# not measured live.
SCAN_PERSON_COVERAGE_SKIP_FRAC = 0.35

# A tracked person not matched by any detection for this long (wall-clock
# seconds) is dropped, along with their rolling-window history - otherwise
# someone who walks out of frame and back in would incorrectly inherit a
# stale smoothed distance instead of the risk score correctly resetting.
PERSON_MATCH_IOU_THRESHOLD = 0.2
PERSON_MATCH_CENTER_DIST_FRAC = 0.15
PERSON_STALE_SECONDS = 1.0

# Rolling window length in FRAMES (not seconds) per (person, hazard) pair,
# per CLAUDE.md decision 5 ("~5-10 frames"). Unmeasured/untuned midpoint.
ROLLING_WINDOW_SIZE = 8

# Zone thresholds on NORMALIZED distance (raw pixel distance / frame
# diagonal - decision 5 requires resolution-independence, not raw pixels).
# THESE ARE A FIRST GUESS, not a measured result - unchanged since Phase 4
# kickoff (docs/decision-log.md, 2026-08-12), still awaiting live tuning.
RISK_ZONE_RED_MAX = 0.15
RISK_ZONE_ORANGE_MAX = 0.30
RISK_ZONE_YELLOW_MAX = 0.50
RISK_ZONE_NONE = "none"
RISK_ZONE_ORDER = ("none", "yellow", "orange", "red")

# --- Hazard entry state / origin --------------------------------------------

HAZARD_STATE_PENDING = "pending"
HAZARD_STATE_CONFIRMED = "confirmed"
HAZARD_STATE_DISMISSED = "dismissed"

# `origin` records WHICH detector proposed an entry, purely to decide which
# mechanism is responsible for keeping it current - it has no bearing on
# alerting (that's `state` + `is_first_scan`, see hazard_alerts_on_approach).
#   NAMED - the per-frame YOLO pass (oven/microwave/refrigerator) or the
#     cadenced wall-socket pass. Re-checked every time its own detector
#     runs, so its bbox stays fresh on a match; nothing here ever removes it
#     (a fridge does not legitimately vanish mid-session the way a small
#     object left on a scanned surface can).
#   SCAN - the periodic class-agnostic room scan. Subject to
#     HazardMap.apply_scan_candidates' arrived/removed diffing and the
#     dismissal re-raise check - the only origin either of those touches.
#   SEED - a manually seeded entry (--seed-hazard), added directly as
#     CONFIRMED for deterministic zone-escalation testing. Untouched by
#     either detector.
HAZARD_ORIGIN_NAMED = "named"
HAZARD_ORIGIN_SCAN = "scan"
HAZARD_ORIGIN_SEED = "seed"

# Named-class -> hazard-map label grouping. Only classes Phase 3 measured as
# reliable without training (docs/decision-log.md, 2026-08-12): oven and
# microwave fold into one "oven_microwave" concept because both classes fire
# on the same physical countertop object, not two different objects. "chair"
# is deliberately excluded - a live test showed it repeatedly false-firing
# on a coffee table/shelf structure, and a chair was never really the
# hazard anyway (the hazard is whatever ends up placed on a reachable
# surface, which the room scan is meant to catch).
HAZARD_LABEL_BY_CLASS_NAME = {
    "oven": "oven_microwave",
    "microwave": "oven_microwave",
    "refrigerator": "refrigerator",
}

# --- Wall-socket open-vocabulary detection ----------------------------------
#
# A socket is flush with a wall, so it is never "an object sitting on a
# surface" and is structurally invisible to the room scan below - CLAUDE.md
# decision 7 keeps this as the one extra named detector earning its keep.
# Model/imgsz/conf choices are the measured values from Phase 3/4 (see
# cv/measurements/openvocab.csv): yolov8s-worldv2.pt reached 0.90 confidence
# at imgsz 1600 and 0.85 at imgsz 1280 - imgsz 1280 is the default since it's
# within 0.05 of 1600's ceiling at near-identical inference cost. conf 0.4
# sits below the real-socket range's floor (0.48-0.90) with margin, well
# above the measured noise median (0.02-0.08).
DEFAULT_SOCKET_MODEL = "yolov8s-worldv2.pt"
DEFAULT_SOCKET_PROMPTS = ["wall socket"]
DEFAULT_SOCKET_IMGSZ = 1280
DEFAULT_SOCKET_CONF = 0.4
# Wall-clock seconds between socket-detection passes - sockets are static
# once found and this is Layer A, not Layer B, so a cadence (not every
# frame) is deliberate, not an oversight. Unmeasured first guess.
DEFAULT_SOCKET_SCAN_INTERVAL_SECONDS = 2.0
SOCKET_HAZARD_LABEL = "wall_socket"

# --- Periodic room scan (class-agnostic segmentation) -----------------------
#
# CLAUDE.md decision 3: "every few seconds," explicitly not latency-critical
# since this is Layer A. Unmeasured first guess, cheap to retune via
# --scan-interval once someone is watching this live.
DEFAULT_SCAN_INTERVAL_SECONDS = 5.0
SCAN_HAZARD_LABEL = "object"

# --- Overlay colors ----------------------------------------------------------
#
# Distinct from person boxes (green) and from each risk zone's connector-
# line color, so "hazard-map entry state" is never confused with "risk
# level right now" at a glance - those are two different axes (see the
# module docstring's Layer A/B split).
PERSON_BOX_COLOR = (0, 255, 0)  # green (BGR)
HAZARD_STATE_BOX_COLOR = {
    HAZARD_STATE_CONFIRMED: (0, 0, 255),  # red - a human confirmed this is a hazard
    HAZARD_STATE_DISMISSED: (140, 140, 140),  # grey - a human said "not a hazard"
}
# PENDING is split into two colors because its ALERTING behaviour differs
# (see hazard_alerts_on_approach) and the overlay should make that visible,
# not just the state name:
PENDING_FIRST_SCAN_BOX_COLOR = (255, 255, 0)  # cyan - awaiting review, room's
# normal starting state, does not alert yet.
PENDING_ARRIVED_BOX_COLOR = (0, 140, 255)  # orange - awaiting review, but
# arrived after the first scan, so it alerts on approach same as a
# confirmed hazard ("unreviewed means unknown, and unknown is dangerous").
# The entry currently sitting at the front of the review queue (about to be
# judged) also gets a white outline on top of its state color, so "this box
# is the one awaiting your h/n keypress right now" is never confused with
# "this box is just pending in general."
REVIEW_CANDIDATE_OUTLINE_COLOR = (255, 255, 255)  # white (BGR)
ZONE_COLORS = {
    "red": (0, 0, 255),
    "orange": (0, 140, 255),
    "yellow": (0, 255, 255),
    RISK_ZONE_NONE: (140, 140, 140),
}

# How long a "new object" banner stays on screen after arrival/re-raise.
ALERT_BANNER_SECONDS = 4.0

# --- Phase 5: alert lifecycle, rolling buffer, clips, audio -----------------
#
# CLAUDE.md decision 6's ~5-7s clip and decision 4's alert behaviour need a
# real event to hang state off - the pre-Phase-5 code had none, only a single
# overwritable alert_text/alert_until slot with no identity, no cooldown, no
# dedup, which would re-fire continuously for a hazard sitting in RED. See
# AlertManager below for the replacement.
#
# ALERT_HOLD_SECONDS is exit hysteresis, not entry debounce: a proximity
# event stays open (no re-alert, no re-clip) until the hazard (keyed per
# hazard since 2026-11-28, was per (person, hazard) pair)
# has gone unseen in a scored zone for this long. Measured directly against
# the 2026-08-22 unreviewed-approach recording
# (cv/captures/Screen Recording 2026-08-22 at 13.34.16.mov): one continuous
# walk toward one object flickered RED->ORANGE->RED twice, with dips up to
# 0.75s, DESPITE the existing 8-frame rolling window already smoothing the
# raw distance - more smoothing alone would not have prevented it. 2.0s
# gives ~2.7x margin over the worst dip actually observed. A pure
# edge-triggered design (alert only on the none->red transition) was
# considered and rejected: it would have re-armed after each dip and fired 3
# separate alerts/clips for what a parent would experience as one approach.
ALERT_HOLD_SECONDS = 2.0

# Global (not per-pair) pacing on actually VOICING an alert - added
# 2026-08-26 after a live test found two things stacking into what felt
# like six alarms at once: (1) HazardMap's dismissal re-raise (deliberately
# sensitive per Shaked's 2026-08-13 "better safe than sorry" ruling) flipped
# the SAME physical spot between DISMISSED and PENDING four times in a row,
# and every single re-raise fired its own independent, unthrottled
# new-object alert; (2) that burst landed in the same few seconds as a real
# proximity escalation into RED. ALERT_HOLD_SECONDS above already prevents
# ONE hazard's event from re-alerting on its own flicker; nothing
# previously stopped DIFFERENT signals - or repeated new-object pulses for
# a single re-raising hazard, which have no per-pair hysteresis at all -
# from all voicing independently. See AlertArbiter: this does not change
# WHETHER AlertManager considers something worth an alert (that logic is
# unchanged), only whether THIS PARTICULAR MOMENT is when the parent
# actually gets interrupted about it.
# 2.5 originally, raised to 5.0, then back down to 3.5 (Shaked, 2026-09-12 -
# live testing after the collection-window fix below still felt "too messy"
# back to back at 2.5; 5.0 was tried and dialed back to 3.5).
GLOBAL_ALERT_MIN_INTERVAL_SECONDS = 3.5

# Live test, 2026-09-12, TWICE the same day (first attempt below was
# incomplete - see the second comment paragraph): a parent could hear TWO
# alert clips within a few seconds of each other for genuinely different
# things - "baby getting close" AND "hazard detected," or "baby getting
# close" AND "immediate danger."
#
# First attempt (incomplete): only RED cancelled a still-settling lower
# signal, since RED is deliberately exempt from GLOBAL_ALERT_MIN_INTERVAL_
# SECONDS' pacing window (AlertArbiter's docstring - "must never wait its
# turn"), so a lower-priority signal that had ALREADY been approved and
# voiced moments earlier could not be un-said once RED arrived right after
# it. That fix (holding every non-RED release briefly before speaking it)
# closed the RED-vs-lower case, but NOT two non-RED signals close together:
# each is approved by its OWN, separate GLOBAL_ALERT_MIN_INTERVAL_SECONDS
# window (AlertArbiter.offer() only compares priority among signals
# competing WITHIN one window), so "hazard detected" grabbing an open window
# the instant it occurred, followed shortly after by "baby getting close"
# having to wait its own separate turn ~2.5s later, meant both still got
# voiced eventually - just spaced apart, not simultaneous.
#
# Real fix: AlertDispatcher now collects EVERY non-RED signal for this long
# BEFORE it is ever submitted to the arbiter at all (see AlertDispatcher.
# _join_collection/_flush_collection) - only the single highest-priority
# signal seen during a collection window is ever submitted onward; anything
# it beat is recorded (not dropped - Shaked reversed that call the same day)
# but never spoken. RED still bypasses collection entirely and cancels
# whatever was collecting, unchanged from the first attempt. Chosen small
# enough that a lone, uncontested alert (the overwhelming majority) still
# feels immediate.
ALERT_SPEAK_SETTLE_SECONDS = 0.4

# CLAUDE.md decision 6: a critical (red) alert stitches the rolling buffer's
# preceding ~5s plus ~2 more seconds of live tail into a saved clip.
ROLLING_BUFFER_SECONDS = 5.0
CLIP_TAIL_SECONDS = 2.0

# Nominal frame rate used to size the rolling buffer (in FRAMES, not
# seconds) and as the fixed playback fps written into a saved clip's header.
# NOT read from the live smoothed_fps - that fluctuates frame to frame, and
# a clip's playback rate has to be fixed once at write time. 15.0 is the
# steady-state FPS actually measured live post-Phase-4-reset
# (docs/decision-log.md, 2026-08-22), not a guess.
DEFAULT_TARGET_FPS = 15.0

# Global disk-safety backstop, deliberately NOT per-hazard: a parent camped
# at the edge of RED for minutes should not fill the disk with clips no
# matter how the per-event hysteresis above behaves. Separate from
# ALERT_HOLD_SECONDS on purpose - hold controls when an EVENT ends, this
# controls how often a NEW clip file can start, even across different
# events/hazards.
CLIP_MIN_INTERVAL_SECONDS = 30.0

# JPEG quality for the rolling buffer's frames. Measured
# (docs/decision-log.md, 2026-08-22 Phase 5 entry): q75 at the FULL capture
# resolution (no downscaling) averages ~200KB/frame across 10 real captures
# from cv/captures/ (111-245KB range) - a 5s/75-frame buffer is ~15MB, a 32x
# reduction from holding raw 1080p frames (~467MB for the same 5s), at
# ~2.7ms/frame encode cost (~4% of one 15-FPS frame's 66.7ms budget).
# Downscaling was considered and rejected: it saves another ~10MB against an
# already-negligible number, in exchange for a lower-resolution saved clip.
ROLLING_BUFFER_JPEG_QUALITY = 75

# H.264 in an mp4 container, falling back to mp4v if the platform's OpenCV
# build lacks an avc1 encoder. Measured on 105 real (non-synthetic) frames
# at 960x540: avc1 wrote a 0.75MB file in ~194ms, mp4v wrote a 2.28MB file
# in ~130ms - avc1 is chosen for the smaller file and because Phase 7/8 will
# want these playable in a browser, and ~200ms either way is why clip
# writing runs on a background thread (see ClipRecorder) rather than inline
# in the frame loop.
CLIP_FOURCC_PRIMARY = "avc1"
CLIP_FOURCC_FALLBACK = "mp4v"

DEFAULT_CLIPS_DIR = "clips/pending"
# Relative to CWD (this project's own convention is to run from cv/, e.g.
# "cd cv && python risk_engine.py" - see the module docstring's Usage
# section) - "pending" because CLAUDE.md decision 6 says a saved clip is
# shown to the parent to keep/discard; the keep/discard mechanism itself and
# the auto-delete-if-undecided timeout are explicitly Phase 6's job, not
# this one.

# Phase 6: how often main()'s loop calls sweep_expired_clips() (see
# backend/persistence.py - CLIP_PENDING_TIMEOUT_HOURS, 24h, is the actual
# auto-delete threshold; this is just the polling cadence for checking it).
# A coarse, once-a-minute cadence, reusing the same "wall-clock interval
# tracked against time.monotonic()" idiom already used for
# --scan-interval/--socket-scan-interval above, for consistency rather than
# inventing a different periodic-task pattern in the same loop. Sweeping a
# 24h timeout doesn't need finer granularity than this.
DEFAULT_SWEEP_INTERVAL_SECONDS = 60.0

DEFAULT_AUDIO_DIR = "audio"
# Pre-recorded voice clips, per CLAUDE.md decision 4 ("pre-recorded audio
# clips, not live TTS"). Someone has to actually record these; AudioPlayer
# below logs a warning once per missing file and keeps running rather than
# blocking Phase 5 on that dependency.
AUDIO_HAZARD_DETECTED = "hazard_detected.wav"
AUDIO_BABY_GETTING_CLOSE = "baby_getting_close.wav"
AUDIO_IMMEDIATE_DANGER = "immediate_danger.wav"

ALERT_KIND_PROXIMITY = "proximity"
ALERT_KIND_NEW_OBJECT = "new_object"


# --- geometry helpers -------------------------------------------------------


def bbox_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def bbox_iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def normalized_center_distance(box_a, box_b, frame_diagonal: float) -> float:
    """Euclidean distance between two bbox centers, normalized by frame
    diagonal - CLAUDE.md decision 5's exact model. Deliberately NOT also
    normalized by hazard bbox size (decision 5 says "and/or"); frame
    diagonal alone is simpler to reason about and is revisited only if live
    testing shows it isn't resolution-independent enough in practice.
    """
    (ax, ay), (bx, by) = bbox_center(box_a), bbox_center(box_b)
    dist = math.hypot(ax - bx, ay - by)
    return dist / frame_diagonal if frame_diagonal > 0 else 0.0


def classify_zone(normalized_distance: float) -> str:
    if normalized_distance < RISK_ZONE_RED_MAX:
        return "red"
    if normalized_distance < RISK_ZONE_ORANGE_MAX:
        return "orange"
    if normalized_distance < RISK_ZONE_YELLOW_MAX:
        return "yellow"
    return RISK_ZONE_NONE


def zone_rank(zone: str) -> int:
    return RISK_ZONE_ORDER.index(zone)


def find_match(new_box, entries, frame_diagonal, iou_threshold, center_dist_frac, label=None):
    """Return the best-matching entry for `new_box` among `entries` (any
    object exposing a `.bbox` attribute), or None if nothing clears either
    threshold.

    An entry matches if its IoU with `new_box` clears `iou_threshold` OR its
    normalized center distance is within `center_dist_frac` - either
    condition alone can miss real matches (a box that shrank/grew a bit
    still has close centers; a box that shifted sideways at a fixed size
    still has decent IoU), so either is accepted. Ties are broken by
    preferring the highest IoU. If `label` is given, only entries whose
    `.label` equals it are considered.
    """
    best = None
    best_iou = -1.0
    for entry in entries:
        if label is not None and getattr(entry, "label", None) != label:
            continue
        iou = bbox_iou(new_box, entry.bbox)
        center_dist = normalized_center_distance(new_box, entry.bbox, frame_diagonal)
        if iou >= iou_threshold or center_dist <= center_dist_frac:
            if iou > best_iou:
                best = entry
                best_iou = iou
    return best


def dedupe_candidates(candidates: list, iou_threshold: float = SCAN_DUPLICATE_IOU_THRESHOLD) -> list:
    """Step 3's duplicate-candidate fix: segmentation sometimes proposes two
    overlapping boxes for the same physical object. Keep the first of any
    group of candidates whose IoU with an already-kept candidate clears
    `iou_threshold`, drop the rest. Order-preserving, pure geometry - no
    frame/model dependency, so it's directly testable.
    """
    kept: list = []
    for candidate in candidates:
        if any(bbox_iou(candidate, k) >= iou_threshold for k in kept):
            continue
        kept.append(candidate)
    return kept


def _fmt_bbox(bbox) -> str:
    """Short, log-friendly bbox text, e.g. '(812,640)-(860,701)'."""
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    return f"({x1},{y1})-({x2},{y2})"


def touches_frame_edge(bbox, frame_width: int, frame_height: int,
                       margin_frac: float = SCAN_EDGE_MARGIN_FRAC) -> bool:
    """True if `bbox` comes within margin_frac of the frame size of any
    picture edge - see SCAN_EDGE_MARGIN_FRAC."""
    x1, y1, x2, y2 = bbox
    mx, my = frame_width * margin_frac, frame_height * margin_frac
    return x1 <= mx or y1 <= my or x2 >= frame_width - mx or y2 >= frame_height - my


def crop_bbox(frame, bbox):
    """Clamp `bbox` to `frame`'s bounds and return the cropped region (a
    copy, so it survives after `frame` itself is overwritten next
    iteration), or None if the clamped region is empty.
    """
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    h, w = frame.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    if x2c <= x1c or y2c <= y1c:
        return None
    return frame[y1c:y2c, x1c:x2c].copy()


def fingerprint_changed(
    fingerprint, frame, bbox, threshold: float = DISMISS_REAPPEAR_CHANGE_FRAC, label: str = None
) -> bool:
    """Step 4: has the spot behind a DISMISSED entry changed materially
    since it was dismissed? `fingerprint` is the crop captured at dismissal
    time (see HazardMap.dismiss). Reuses region_change_frac's pixel-diff
    core (measure_change_detection.py) rather than inventing a new
    comparison.

    `bbox` MUST be the entry's STABLE fingerprint_bbox (the region recorded
    at dismiss time), NOT that scan's own fresh candidate bbox - fixed
    2026-08-26 after live testing showed one object re-raising on nearly
    every scan. The room scan's segmentation boundary is not pixel-
    identical run to run even for a completely static object (worse for a
    thin/irregular shape), so comparing against each scan's own wobbling
    box was measuring "we sampled different pixels this time" as "the scene
    changed" - not a real signal. Cropping the SAME region every time (this
    function still resizes if the two crops' shapes differ slightly, since
    crop_bbox can clip differently right at a frame edge) removes that
    noise source without touching what counts as a real change.

    Missing/degenerate input (no fingerprint recorded, or the current frame
    can't produce a matching crop) returns True - err toward re-asking
    rather than silently trusting a comparison that couldn't actually run,
    per Shaked's "better safe than sorry" ruling.

    `label`, if given, prints the computed change fraction - a lightweight,
    opt-in diagnostic (added 2026-08-26 alongside this fix) so a live run's
    terminal output shows the REAL measured numbers if this still trips
    unexpectedly, instead of guessing at DISMISS_REAPPEAR_CHANGE_FRAC blind.
    None (the default) prints nothing; existing callers/tests are
    unaffected.
    """
    if fingerprint is None or fingerprint.size == 0:
        if label:
            print(f"  [fingerprint] {label}: no fingerprint recorded - treating as changed")
        return True
    current_crop = crop_bbox(frame, bbox)
    if current_crop is None:
        if label:
            print(f"  [fingerprint] {label}: current crop unavailable - treating as changed")
        return True
    if current_crop.shape != fingerprint.shape:
        current_crop = cv2.resize(current_crop, (fingerprint.shape[1], fingerprint.shape[0]))
    local_bbox = (0, 0, fingerprint.shape[1], fingerprint.shape[0])
    frac = region_change_frac(fingerprint, current_crop, local_bbox)
    if label:
        print(f"  [fingerprint] {label}: change_frac={frac:.3f} (threshold={threshold})")
    return frac > threshold


def person_coverage_frac(person_boxes, frame_width: int, frame_height: int) -> float:
    """Rough fraction of the frame covered by tracked people, used to decide
    whether to defer a scan (SCAN_PERSON_COVERAGE_SKIP_FRAC). Sums bbox
    areas without correcting for overlap between multiple people - a
    deliberate simplification (this project targets a single-child home,
    not a crowd), fine for a threshold check that only needs to be roughly
    right.
    """
    frame_area = float(frame_width * frame_height)
    if frame_area <= 0:
        return 0.0
    total = sum(max(0.0, (x2 - x1) * (y2 - y1)) for x1, y1, x2, y2 in person_boxes)
    return min(1.0, total / frame_area)


# --- Layer A: hazard map ----------------------------------------------------


@dataclass
class HazardEntry:
    id: int
    label: str
    bbox: tuple[float, float, float, float]
    origin: str  # HAZARD_ORIGIN_NAMED / _SCAN / _SEED
    state: str = HAZARD_STATE_PENDING
    is_first_scan: bool = False
    last_seen: float = 0.0
    hits: int = 1
    # Only meaningful for origin == HAZARD_ORIGIN_SCAN: consecutive periodic
    # scans this entry went unmatched. Reset to 0 on every match, entry is
    # removed once this reaches UNREVIEWED_ABSENT_SCANS_REQUIRED or
    # JUDGED_ABSENT_SCANS_REQUIRED, depending on whether a parent judged it.
    absent_scans: int = 0
    # Only set once state == HAZARD_STATE_DISMISSED (see HazardMap.dismiss):
    # a small crop of the frame at the moment of dismissal, compared against
    # later scans via fingerprint_changed() to decide whether to re-raise.
    fingerprint: object = None
    # The STABLE bbox `fingerprint` was cropped from - reused for cropping
    # every later scan's comparison frame too, instead of that scan's own
    # fresh candidate bbox. Added 2026-08-26 after live testing showed one
    # object re-raising on nearly every single scan even with the
    # consecutive-scan guard above: the comparison was cropping a
    # DIFFERENT bbox each scan (the room scan's segmentation boundary isn't
    # pixel-identical run to run even for a completely static object -
    # especially a thin/irregular shape), so it was measuring "different
    # pixels sampled" as "the scene changed," not real content change. This
    # field keeps the sampled region fixed so the comparison actually
    # answers "does this exact patch of the frame look different," matching
    # Shaked's own framing: "if nothing came or moved in the frame, nothing
    # should be alarted."
    fingerprint_bbox: tuple = None
    # Only meaningful while state == HAZARD_STATE_DISMISSED: consecutive
    # scans in a row fingerprint_changed() has read as "different from the
    # dismissal-time crop." Reset to 0 the moment a scan reads unchanged -
    # this is a jitter guard, the same shape as absent_scans/
    # SCAN_CONSECUTIVE_SCANS_REQUIRED above, added 2026-08-26 after a live
    # test found one visually ambiguous object re-raising and requiring a
    # fresh dismiss every scan cycle (~5s) because a single noisy pixel-diff
    # comparison was enough to trip DISMISS_REAPPEAR_CHANGE_FRAC. See
    # DISMISS_REAPPEAR_CONSECUTIVE_SCANS_REQUIRED.
    changed_scans: int = 0


@dataclass
class _Provisional:
    """A scan-origin candidate seen exactly once, not yet matched a second
    consecutive time - see SCAN_CONSECUTIVE_SCANS_REQUIRED and
    HazardMap.apply_scan_candidates. Not yet a HazardEntry: it has no id, no
    state, and is never drawn or scored.
    """

    bbox: tuple[float, float, float, float]
    is_first_scan: bool


@dataclass
class ScanDiffResult:
    """What one HazardMap.apply_scan_candidates() call did, for the caller
    (main()) to react to - enqueue newly-visible entries for review, alert
    on the ones that mean "something new is here right now," and drop
    removed entries from the review queue if they happened to be sitting in
    it.
    """

    arrived: list = field(default_factory=list)
    reraised: list = field(default_factory=list)
    removed: list = field(default_factory=list)
    # 2026-11-28: entries forgotten earlier (missed too many scans) and seen
    # again in an UNCHANGED spot - put back exactly as they were (same id,
    # same state), silently. Pending ones go back on the review queue.
    restored: list = field(default_factory=list)


# Shaked, 2026-09-12, second pass the same day: "hazard detected" was STILL
# firing on a child entering frame after the first person-occlusion fixes
# (absence-counting, fingerprint-reraise). Root cause, found by actually
# re-reading what those fixes reuse: all three person-occlusion checks in
# this file (absence-counting below, the fingerprint-reraise guard below,
# and new_object_alert_suppressed_by_person further down) reused
# PERSON_OVERLAP_THRESHOLD (0.3) - the SAME threshold generate_scan_
# candidates already uses to decide whether to even PROPOSE a segment as a
# candidate at all. That threshold is deliberately lenient (decision 3:
# "over-flagging is acceptable by design - it costs one tap"), tuned for a
# human reviewing a queue, not for deciding whether to interrupt with a
# sound. A stray limb/hand/hair segment that only grazes 10-25% of a tight,
# axis-aligned YOLO person box clears the review-queue bar fine but was
# ALSO clearing the alert-suppression bar - the same number was being asked
# to do two different jobs with two different acceptable error rates.
#
# Fix: a separate, much stricter pair of constants for alert-suppression
# specifically, used through this one shared helper instead of three
# separate inline checks. Padding accounts for YOLO's box often not fully
# enclosing an outstretched limb, which segmentation can still find as an
# unsuppressed blob right at its edge. Unmeasured first guesses, like
# PERSON_OVERLAP_THRESHOLD itself was - retune once tested live.
ALERT_PERSON_OVERLAP_THRESHOLD = 0.05
ALERT_PERSON_PAD_FRAC = 0.3


def person_occludes(box: tuple, person_boxes) -> bool:
    """True if any live person's PADDED bbox covers more than
    ALERT_PERSON_OVERLAP_THRESHOLD of `box`'s own area - the shared,
    deliberately stricter-than-candidate-generation test behind every place
    this file has to tell "a live person" apart from "a genuinely new or
    changed object": the absence-counting guard and the fingerprint-reraise
    guard below, and new_object_alert_suppressed_by_person further down.
    """
    box_dict = {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}
    for p in person_boxes:
        w, h = p[2] - p[0], p[3] - p[1]
        padded = {
            "x1": p[0] - w * ALERT_PERSON_PAD_FRAC, "y1": p[1] - h * ALERT_PERSON_PAD_FRAC,
            "x2": p[2] + w * ALERT_PERSON_PAD_FRAC, "y2": p[3] + h * ALERT_PERSON_PAD_FRAC,
        }
        if overlap_frac_of_a(box_dict, padded) > ALERT_PERSON_OVERLAP_THRESHOLD:
            return True
    return False


class QuietReference:
    """The second witness for new-object arrivals (see ARRIVAL_CHANGE_FRAC):
    a picture of the room taken at the last quiet moment, and a question
    asked of it: did this spot's pixels actually change since then?

    In memory only, like HazardMap - a new session starts with no reference,
    per CLAUDE.md decision 3's "no persistence between sessions".

    The reference must never silently absorb an object nobody has decided
    on yet - otherwise a coin could be copied into the "normal room" picture,
    then read as unchanged and never alert. The first version only protected
    candidates seen exactly once, which docs-agent's audit (2026-11-28)
    showed wasn't enough: if the scan missed the coin on the wrong scan, the
    next refresh absorbed it for good. So `update()` is conservative by
    construction:
      - Pixels that changed only a little (below DIFF_THRESHOLD, the same
        grey-level step region_change_frac counts as "changed") are
        absorbed. That's slow lighting drift, and absorbing it every refresh
        keeps it from ever adding up.
      - Pixels that changed a lot are KEPT OLD, unless they sit inside a
        spot the map already knows (`known_bboxes`), which is accounted for.
        A dropped object the scan hasn't proposed yet therefore stays
        "changed" until the scan sees it and it goes through the normal
        arrival path.
      - If a large part of the whole frame changed at once
        (REFERENCE_GLOBAL_CHANGE_FRAC - a lamp switched on, the sun coming
        out), it's a lighting event, not an object, and everything is
        absorbed. This is the one case where an unproposed object could be
        absorbed alongside the lighting change: a deliberate, rare
        tradeoff against permanent false alarms after every light switch.
      - `protected_bboxes` (candidates seen once, waiting for their second
        sighting) always keep the old pixels, even in a lighting event.
    The failure mode left is the safe one: a big change the scan never
    proposes (say, a moved chair) stays "changed", so scan flicker on it can
    still alert - the old behaviour, not a silent miss.
    """

    def __init__(self):
        self.frame = None

    def has_reference(self) -> bool:
        return self.frame is not None

    @staticmethod
    def _gray(image):
        return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), CHANGE_BLUR_KERNEL, 0)

    @staticmethod
    def _clip(bbox, width, height):
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)
        return max(0, x1), max(0, y1), min(width, x2), min(height, y2)

    def update(self, frame, known_bboxes=(), protected_bboxes=()) -> None:
        old = self.frame
        if old is None or old.shape != frame.shape:
            self.frame = frame.copy()
            return
        height, width = frame.shape[:2]
        big_change = cv2.absdiff(self._gray(old), self._gray(frame)) >= CHANGE_DIFF_THRESHOLD
        if big_change.mean() >= REFERENCE_GLOBAL_CHANGE_FRAC:
            new_reference = frame.copy()
        else:
            new_reference = np.where(big_change[..., None], old, frame)
            for bbox in known_bboxes:
                x1, y1, x2, y2 = self._clip(bbox, width, height)
                if x2 > x1 and y2 > y1:
                    new_reference[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
        for bbox in protected_bboxes:
            x1, y1, x2, y2 = self._clip(bbox, width, height)
            if x2 > x1 and y2 > y1:
                new_reference[y1:y2, x1:x2] = old[y1:y2, x1:x2]
        self.frame = new_reference

    def change_frac(self, frame, bbox):
        """Fraction of pixels inside `bbox` that changed versus the reference,
        or None if there is no usable reference yet."""
        if self.frame is None or self.frame.shape != frame.shape:
            return None
        return region_change_frac(self.frame, frame, bbox)

    def changed(self, frame, bbox, label: str = None) -> bool:
        """True if the spot changed (or if there's no reference to judge by -
        err toward alerting, which is the behaviour before this existed)."""
        frac = self.change_frac(frame, bbox)
        if frac is None:
            if label is not None:
                print(f"  [arrival] {label}: no quiet reference yet - treating as changed")
            return True
        if label is not None:
            print(f"  [arrival] {label}: change_frac={frac:.3f} (threshold={ARRIVAL_CHANGE_FRAC})")
        return frac >= ARRIVAL_CHANGE_FRAC


class HazardMap:
    """Layer A per CLAUDE.md decision 3: in-memory only, empty at
    construction, never written to or read from disk - a fresh HazardMap()
    every run is the whole point, since a new session cannot assume the
    camera angle/room/lighting match a previous one.
    """

    # Cap on how many forgotten entries are kept for possible restoring.
    FORGOTTEN_MAX = 200

    def __init__(self):
        self.entries: list[HazardEntry] = []
        self._next_id = 1
        self._provisional: list[_Provisional] = []
        # Entries removed for missing too many scans, kept (in memory, this
        # session only) so that if the same spot shows up again UNCHANGED it
        # is restored as it was instead of arriving as brand new. See
        # apply_scan_candidates step 4.
        self._forgotten: list[HazardEntry] = []

    def provisional_bboxes(self) -> list:
        """Candidates seen once and waiting for a second sighting - the
        regions QuietReference.update() must not overwrite yet."""
        return [p.bbox for p in self._provisional]

    def get(self, entry_id: int):
        for entry in self.entries:
            if entry.id == entry_id:
                return entry
        return None

    def _new_entry(self, label, bbox, origin, is_first_scan, state=HAZARD_STATE_PENDING) -> HazardEntry:
        entry = HazardEntry(
            id=self._next_id,
            label=label,
            bbox=bbox,
            origin=origin,
            state=state,
            is_first_scan=is_first_scan,
            last_seen=time.monotonic(),
        )
        self._next_id += 1
        self.entries.append(entry)
        return entry

    def add_seed(self, bbox, label: str) -> HazardEntry:
        """--seed-hazard: added directly as CONFIRMED, for deterministic
        Layer B testing without a real hazard in frame. Not touched by
        either detector (origin is neither NAMED nor SCAN).
        """
        return self._new_entry(
            label, bbox, HAZARD_ORIGIN_SEED, is_first_scan=True, state=HAZARD_STATE_CONFIRMED
        )

    def propose_named(
        self, bbox, label: str, frame_diagonal: float, is_first_scan: bool,
        frame=None, quiet_ref: "QuietReference" = None,
    ) -> tuple[HazardEntry, bool]:
        """The per-frame/named-class and wall-socket detectors' single entry
        point. Matches against existing NAMED-origin entries sharing `label`
        (so an oven detection can never merge into a refrigerator entry);
        refreshes position on a match, otherwise creates a new PENDING
        entry. Returns (entry, created) so the caller can enqueue/alert only
        on genuinely new entries.

        Matches with OCCLUDED_MATCH_IOU_THRESHOLD/OCCLUDED_MATCH_CENTER_
        DIST_FRAC - the WIDER of this file's two match-tolerance pairs - as
        the ONLY threshold, unconditionally, not gated on a person being
        nearby. Live evidence, 2026-09-12 (fifth pass, same day): a
        refrigerator re-announced itself as "hazard detected" TWICE within
        the first couple of seconds of a session, before any person could
        plausibly have been consistently occluding it - so this is ordinary
        YOLO box jitter between frames/detections, not something occlusion
        explains, and gating the retry on a person (this function's own
        previous version) does nothing for it. This label set is small,
        curated, and each label names something large, static, and
        effectively singular in a real home (decision 7) - a duplicate
        "new" alert for the SAME known fridge is a worse, more disruptive
        failure than the (already unlikely, given the wide tolerance still
        requires either real overlap or a close center) risk of merging two
        genuinely separate same-labeled appliances. Scan-origin candidates
        (arbitrary, potentially numerous small objects) are a different risk
        profile and keep the narrower, person-gated retry - see
        apply_scan_candidates.
        """
        candidates = [e for e in self.entries if e.label == label and e.origin == HAZARD_ORIGIN_NAMED]
        match = find_match(bbox, candidates, frame_diagonal, OCCLUDED_MATCH_IOU_THRESHOLD, OCCLUDED_MATCH_CENTER_DIST_FRAC)
        if match is not None:
            match.bbox = bbox
            match.last_seen = time.monotonic()
            match.hits += 1
            return match, False
        # Two witnesses (2026-11-28): a named object first detected
        # mid-session in a spot whose pixels haven't changed since the last
        # quiet moment was there all along - YOLO only now got a confident
        # read on it (live: a wooden cabinet intermittently read as
        # "refrigerator" kept alerting as NEW). Treat it as part of the
        # room's starting state: blue, review queue, no alert.
        if not is_first_scan and quiet_ref is not None and frame is not None:
            if not quiet_ref.changed(frame, bbox, label=f"named '{label}'"):
                is_first_scan = True
        entry = self._new_entry(label, bbox, HAZARD_ORIGIN_NAMED, is_first_scan)
        return entry, True

    def confirm(self, entry_id: int):
        """'h' - a human says this is a hazard."""
        entry = self.get(entry_id)
        if entry is not None:
            entry.state = HAZARD_STATE_CONFIRMED
        return entry

    def dismiss(self, entry_id: int, frame):
        """'n' - a human says this is not a hazard. Records a fingerprint
        crop of the spot so a later scan can tell if it's since changed
        (Step 4) - see fingerprint_changed().
        """
        entry = self.get(entry_id)
        if entry is None:
            return None
        entry.state = HAZARD_STATE_DISMISSED
        entry.fingerprint = crop_bbox(frame, entry.bbox)
        entry.fingerprint_bbox = entry.bbox
        entry.absent_scans = 0
        entry.changed_scans = 0
        return entry

    def apply_scan_candidates(
        self, raw_candidates: list, frame, frame_diagonal: float, is_first_scan_cycle: bool,
        person_boxes: tuple = (), quiet_ref: "QuietReference" = None,
    ) -> ScanDiffResult:
        """The periodic room scan's entire "detect new"/"detect removed"
        mechanism (CLAUDE.md decision 3), run once per scan cadence tick.

        `raw_candidates` is this scan's occupied-spot bboxes, already
        person-suppressed (see generate_scan_candidates), NOT yet
        deduplicated - deduplication happens here first (Step 3's
        duplicate-candidate fix).

        `person_boxes` (added 2026-09-12) is THIS frame's live person boxes,
        used only to protect an EXISTING, already-known entry from being
        wrongly counted as absent - see step 3 below for why this is a real
        bug fix, not a defensive extra.

        Sequence:
          1. Dedupe overlapping candidates from this one scan pass.
          2. Match each candidate against known SCAN-origin entries
             (any state, including DISMISSED - a dismissed spot is still a
             "known spot" for matching purposes). A match refreshes
             position and resets the absence counter; a match against a
             DISMISSED entry additionally checks fingerprint_changed(), and
             re-raises to PENDING once the spot has looked materially
             different for DISMISS_REAPPEAR_CONSECUTIVE_SCANS_REQUIRED
             scans IN A ROW - a single noisy scan bumps the counter but
             does not itself re-raise; a scan that reads unchanged resets
             the counter to 0.
          3. Every known SCAN-origin entry NOT matched this cycle gets its
             absence counter bumped - UNLESS a person is currently standing
             on/near its own location (see person_boxes above), in which
             case this cycle counts as no evidence at all for that entry,
             not absence. Once the counter reaches the entry's threshold
             (JUDGED_ABSENT_SCANS_REQUIRED if the parent ruled on it,
             UNREVIEWED_ABSENT_SCANS_REQUIRED otherwise), the entry is
             removed - and kept in a "forgotten" list for step 4.
          4. Every candidate NOT matched to a known entry is checked against
             last cycle's provisional (seen-once) list. A second consecutive
             sighting promotes it to a real PENDING entry ("arrived");
             anything else becomes this cycle's new provisional list.
             With `quiet_ref` given (2026-11-28, "two witnesses"), outside
             the first scan cycle a candidate only takes that path if its
             pixels changed since the last quiet moment. An UNCHANGED
             candidate never arrives: if it matches a forgotten entry, that
             entry is restored as it was (`restored`); otherwise it's scan
             flicker and is ignored. Spots provisional from the first scan
             cycle are promoted without this check - they ARE the room's
             starting state.
        """
        candidates = dedupe_candidates(raw_candidates)
        scan_entries = [e for e in self.entries if e.origin == HAZARD_ORIGIN_SCAN]

        matched_ids: set[int] = set()
        reraised: list[HazardEntry] = []
        unmatched_candidates: list = []

        for candidate in candidates:
            pool = [e for e in scan_entries if e.id not in matched_ids]
            match = find_match(candidate, pool, frame_diagonal, HAZARD_MATCH_IOU_THRESHOLD, HAZARD_MATCH_CENTER_DIST_FRAC)
            if match is None and person_occludes(candidate, person_boxes):
                # A real object's segmented shape can drift between scans
                # while a person is near it (partial occlusion changes what
                # part of it segmentation sees) - see OCCLUDED_MATCH_IOU_
                # THRESHOLD's comment. Retried only when a person explains
                # the drift, not loosened in general.
                match = find_match(candidate, pool, frame_diagonal, OCCLUDED_MATCH_IOU_THRESHOLD, OCCLUDED_MATCH_CENTER_DIST_FRAC)
            if match is None:
                unmatched_candidates.append(candidate)
                continue
            matched_ids.add(match.id)
            match.bbox = candidate
            match.last_seen = time.monotonic()
            match.hits += 1
            match.absent_scans = 0
            if match.state == HAZARD_STATE_DISMISSED:
                # A person overlapping the STORED fingerprint_bbox is a
                # second, distinct way a child's own presence can look like
                # "the spot changed" - discovered live 2026-09-12 alongside
                # the arrived/removed occlusion bug (see person_boxes below
                # and apply_scan_candidates' docstring): even when the
                # underlying object's own segment survives person-
                # suppression upstream (so this branch is reached at all),
                # the FIXED historical crop this compares against is a
                # DIFFERENT region than that segment, and a child reaching
                # toward/standing near a dismissed object can overlap the
                # fingerprint crop without ever showing up as "person
                # covering the segment" to generate_scan_candidates. Their
                # body in that crop is real pixel change with nothing to do
                # with whether the dismissed object itself moved. Treated
                # exactly like the absence-counting fix: no evidence this
                # cycle, not evidence of a real swap - changed_scans is left
                # untouched, not reset (a reset would be its own false
                # signal that the spot read as genuinely unchanged).
                #
                # person_occludes() (not the bare PERSON_OVERLAP_THRESHOLD
                # used elsewhere) - this decides whether to interrupt with a
                # sound, which needs the stricter, padded test. See that
                # function's comment, 2026-09-12 second pass.
                person_over_fingerprint = person_occludes(match.fingerprint_bbox, person_boxes)
                # Compare against the STABLE fingerprint_bbox, NOT `candidate`
                # (this scan's own fresh, possibly-jittering segmentation
                # box) - see fingerprint_changed's docstring for why using
                # the wobbling candidate box was the actual root cause of
                # near-constant false re-raises, not just occasional noise.
                if person_over_fingerprint:
                    pass
                elif fingerprint_changed(match.fingerprint, frame, match.fingerprint_bbox, label=f"entry #{match.id}"):
                    match.changed_scans += 1
                else:
                    # Read as unchanged this scan - whatever tripped the
                    # comparison before (noise, a lighting blip) didn't
                    # persist, so it's not evidence of a real swap.
                    match.changed_scans = 0
                if match.changed_scans >= DISMISS_REAPPEAR_CONSECUTIVE_SCANS_REQUIRED:
                    match.state = HAZARD_STATE_PENDING
                    # A re-raise is, by definition, not part of the room's
                    # original starting state - the parent already judged
                    # this spot once, so it alerts like any other later
                    # arrival.
                    match.is_first_scan = False
                    match.fingerprint = None
                    match.fingerprint_bbox = None
                    match.changed_scans = 0
                    reraised.append(match)

        removed: list[HazardEntry] = []
        for entry in scan_entries:
            if entry.id in matched_ids:
                continue
            # A person standing on/near this entry's own spot is the SAME
            # reason its candidate never showed up this scan in the first
            # place (generate_scan_candidates suppresses anything a person
            # overlaps, so it can't propose the person's own body as a
            # hazard) - but that suppression happens BEFORE this method ever
            # sees the candidate list, so without this check there is no way
            # to tell "we looked and it's gone" from "we couldn't look,
            # someone was standing there." Confirmed live, 2026-09-12
            # (Shaked: a child approaching an EXISTING, still-unreviewed
            # object - no new hazard anywhere - fired a fresh "new hazard
            # detected" alongside the correct proximity one). The mechanism
            # is identical to JUDGED_ABSENT_SCANS_REQUIRED's bug, one layer
            # earlier: the entry was deleted while occluded, then rediscovered
            # once the child stepped back, producing a real
            # HazardMap.entries.arrived event for an object that was there
            # the whole time. This is evidence-free, not evidence-of-absence,
            # for ANY entry (judged or still-pending) - so it is checked
            # before, not instead of, the judged/pending threshold below.
            # person_occludes() - not the bare PERSON_OVERLAP_THRESHOLD used
            # for candidate generation - see that function's comment,
            # 2026-09-12 second pass: the padded, stricter test is what
            # decides whether an entry survives, ultimately gating whether a
            # false "arrived" alert can fire later from a false removal.
            if person_occludes(entry.bbox, person_boxes):
                continue
            entry.absent_scans += 1
            # A spot the parent has already ruled on gets a far longer
            # absence budget than one still awaiting review - see
            # JUDGED_ABSENT_SCANS_REQUIRED for the live failure this fixes.
            judged = entry.state in (HAZARD_STATE_CONFIRMED, HAZARD_STATE_DISMISSED)
            threshold = JUDGED_ABSENT_SCANS_REQUIRED if judged else UNREVIEWED_ABSENT_SCANS_REQUIRED
            if entry.absent_scans >= threshold:
                removed.append(entry)
        if removed:
            removed_ids = {e.id for e in removed}
            self.entries = [e for e in self.entries if e.id not in removed_ids]
            for entry in removed:
                entry.absent_scans = 0
                entry.changed_scans = 0
            self._forgotten.extend(removed)
            self._forgotten = self._forgotten[-self.FORGOTTEN_MAX:]

        arrived: list[HazardEntry] = []
        restored: list[HazardEntry] = []
        remaining_provisional = list(self._provisional)
        new_provisional: list[_Provisional] = []
        gate = quiet_ref is not None and not is_first_scan_cycle
        for candidate in unmatched_candidates:
            match = find_match(
                candidate, remaining_provisional, frame_diagonal,
                HAZARD_MATCH_IOU_THRESHOLD, HAZARD_MATCH_CENTER_DIST_FRAC,
            )
            if match is not None:
                remaining_provisional = [p for p in remaining_provisional if p is not match]
            if gate and not (match is not None and match.is_first_scan):
                if not quiet_ref.changed(frame, candidate, label=f"scan spot at {_fmt_bbox(candidate)}"):
                    # Nothing was added here. Either a spot we forgot coming
                    # back (restore it as it was), or something that was in
                    # the room all along that the scan hadn't proposed
                    # before - which joins as part of the room's starting
                    # state (blue: review queue, no alert), the same way
                    # propose_named treats it. Never a NEW arrival on its
                    # own. (Dropping it outright, the first version, would
                    # have hidden a real object from review entirely -
                    # docs-agent audit, 2026-11-28.)
                    old = find_match(
                        candidate, self._forgotten, frame_diagonal,
                        HAZARD_MATCH_IOU_THRESHOLD, HAZARD_MATCH_CENTER_DIST_FRAC,
                    )
                    if old is not None:
                        self._forgotten = [e for e in self._forgotten if e is not old]
                        old.bbox = candidate
                        old.last_seen = time.monotonic()
                        old.absent_scans = 0
                        self.entries.append(old)
                        restored.append(old)
                        continue
                    if match is None:
                        new_provisional.append(_Provisional(bbox=candidate, is_first_scan=True))
                        continue
                    # match is a provisional that read CHANGED last scan:
                    # either sighting reading changed is enough - err toward
                    # alerting, fall through to a normal NEW arrival.
            if match is not None:
                entry = self._new_entry(SCAN_HAZARD_LABEL, candidate, HAZARD_ORIGIN_SCAN, match.is_first_scan)
                arrived.append(entry)
            else:
                new_provisional.append(_Provisional(bbox=candidate, is_first_scan=is_first_scan_cycle))
        self._provisional = new_provisional

        return ScanDiffResult(arrived=arrived, reraised=reraised, removed=removed, restored=restored)


def hazard_alerts_on_approach(entry: HazardEntry) -> bool:
    """CLAUDE.md decision 4's table, as code:

        CONFIRMED                            -> alert
        PENDING, arrived after the first scan -> alert (unreviewed = unknown
                                                  = treated as dangerous)
        PENDING, from the first scan          -> no alert (room's normal
                                                  starting state, human
                                                  present reviewing it)
        DISMISSED                             -> never alert
    """
    if entry.state == HAZARD_STATE_CONFIRMED:
        return True
    if entry.state == HAZARD_STATE_PENDING:
        return not entry.is_first_scan
    return False


# --- Human review queue ------------------------------------------------------


class ReviewQueue:
    """A live FIFO of HazardEntry ids awaiting an 'h'/'n' decision. Can
    receive new items at any time (from either detector, for as long as the
    camera runs) - there is no fixed startup list and no "review is closed"
    state, per CLAUDE.md decision 3.
    """

    def __init__(self):
        self._ids: deque[int] = deque()

    def __len__(self) -> int:
        return len(self._ids)

    def enqueue(self, entry_id: int) -> None:
        self._ids.append(entry_id)

    def current_id(self):
        return self._ids[0] if self._ids else None

    def ids(self) -> list[int]:
        """The queue's actual membership, in FIFO order, as a plain list.

        Added in Phase 7 for /risk_status -> /review. It matters that this is
        the real queue rather than something a client can re-derive: the
        queue and "every pending hazard" can differ (a pending entry the scan
        forgot and later restored is re-enqueued at the back, not in its old
        place), and a client reconstructing one from the other could show a
        parent items in the wrong order. (Skip, which used to empty the queue
        outright, was removed 2026-11-28.) Order
        matters for the same reason - the queue is strictly FIFO (only
        current_id() is decidable), so an id-sorted approximation would name
        the wrong "next up".
        """
        return list(self._ids)

    def advance(self) -> None:
        """'h'/'n' - the current item has been decided, move to the next."""
        if self._ids:
            self._ids.popleft()

    def discard(self, entry_id: int) -> None:
        """Remove one specific id from wherever it sits in the queue - used
        when the scan's own removal logic clears a HazardEntry that was
        still awaiting review.
        """
        if entry_id in self._ids:
            self._ids = deque(i for i in self._ids if i != entry_id)


# --- Periodic room scan: candidate generation -------------------------------


def generate_scan_candidates(frame, seg_model, person_boxes, imgsz: int, device: str) -> list:
    """One scan cycle's occupied-spot candidates: runs
    measure_segmentation.py's segment_frame()/apply_filter() (imported
    unmodified) against `frame`, person-suppressed using THIS script's own
    already-computed person boxes (no second person-detection model). Called
    on a cadence from main(), not once at startup - CLAUDE.md decision 3.

    Returns a plain list of (x1, y1, x2, y2) bboxes in `frame`'s own pixel
    coordinates.
    """
    segments = segment_frame(seg_model, frame, imgsz, device)
    person_dicts = [{"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]} for b in person_boxes]
    filtered = seg_apply_filter(
        segments, person_dicts, MIN_AREA_FRAC, SCAN_MAX_AREA_FRAC, PERSON_OVERLAP_THRESHOLD,
        MIN_EXTENT, y_containment_frac=None, min_aspect_ratio=None,
    )
    height, width = frame.shape[:2]
    boxes = [(seg["x1"], seg["y1"], seg["x2"], seg["y2"]) for seg in filtered]
    # 2026-11-28: drop spots cut off by the picture edge - see
    # SCAN_EDGE_MARGIN_FRAC.
    return [b for b in boxes if not touches_frame_edge(b, width, height)]


# --- Layer B: person tracking + proximity scoring ---------------------------


@dataclass
class PersonEntry:
    id: int
    bbox: tuple[float, float, float, float]
    last_seen: float


class PersonTracker:
    """A minimal nearest-match tracker, NOT a real multi-object tracker (no
    motion model, no optimal assignment, no re-identification after
    occlusion) - adequate for a single-camera proximity signal, flagged as a
    known simplification rather than presented as more than it is. Exists so
    Layer B's rolling window can be keyed per (person, hazard) pair across
    frames instead of resetting every frame's smoothing.
    """

    def __init__(self):
        self.entries: list[PersonEntry] = []
        self._next_id = 1

    def update(self, detection_boxes, frame_diagonal: float) -> list[PersonEntry]:
        now = time.monotonic()
        claimed_ids: set[int] = set()
        live: list[PersonEntry] = []

        for box in detection_boxes:
            match = find_match(
                box, [e for e in self.entries if e.id not in claimed_ids], frame_diagonal,
                PERSON_MATCH_IOU_THRESHOLD, PERSON_MATCH_CENTER_DIST_FRAC,
            )
            if match is not None:
                match.bbox = box
                match.last_seen = now
                claimed_ids.add(match.id)
                live.append(match)
            else:
                entry = PersonEntry(id=self._next_id, bbox=box, last_seen=now)
                self._next_id += 1
                self.entries.append(entry)
                claimed_ids.add(entry.id)
                live.append(entry)

        self.entries = [e for e in self.entries if now - e.last_seen <= PERSON_STALE_SECONDS]
        return live


def score_frame(live_persons, hazard_entries, frame_diagonal: float, rolling_windows: dict):
    """Layer B core: for every live person x every ALERT-ELIGIBLE hazard-map
    entry (caller filters by hazard_alerts_on_approach before calling this),
    compute the normalized center distance, push it into that pair's rolling
    window, and classify the smoothed distance into a zone.

    Returns (per_person, frame_risk):
      per_person: {person_id: (HazardEntry, smoothed_distance, zone)} - each
        live person's nearest hazard by smoothed distance.
      frame_risk: the single highest-ranked zone this frame across every
        pair, for the corner-text readout and for `/risk_status` (Phase 7) -
        carries hazard_id/hazard_bbox so a client can identify and highlight
        the specific hazard without drawing its own connector line.
    """
    per_person: dict[int, tuple] = {}
    frame_risk = {
        "zone": RISK_ZONE_NONE, "value": None, "person_id": None, "hazard_label": None,
        "hazard_id": None, "hazard_bbox": None,
    }

    for person in live_persons:
        best = None
        for hazard in hazard_entries:
            raw_distance = normalized_center_distance(person.bbox, hazard.bbox, frame_diagonal)
            key = (person.id, hazard.id)
            window = rolling_windows[key]
            window.append(raw_distance)
            smoothed = sum(window) / len(window)
            zone = classify_zone(smoothed)

            if best is None or smoothed < best[1]:
                best = (hazard, smoothed, zone)
            if zone_rank(zone) > zone_rank(frame_risk["zone"]):
                frame_risk = {
                    "zone": zone, "value": smoothed, "person_id": person.id, "hazard_label": hazard.label,
                    "hazard_id": hazard.id, "hazard_bbox": hazard.bbox,
                }

        if best is not None:
            per_person[person.id] = best

    return per_person, frame_risk


# --- Phase 5: alert lifecycle -----------------------------------------------


@dataclass
class AlertEvent:
    """One thing a parent needs to be told about, with an identity that
    survives across frames - the replacement for the pre-Phase-5 single
    overwritable alert_text/alert_until slot. Two kinds share this shape:

      PROXIMITY  - someone near a hazard, in a scored zone (one event per
                   hazard since 2026-11-28).
        Opened the first time a pair enters yellow/orange/red, held open by
        ALERT_HOLD_SECONDS of hysteresis (see AlertManager.update_proximity),
        closed after that long unseen. `person_id`/`peak_zone` are
        meaningful; `reason` is not.
      NEW_OBJECT - a hazard-map entry that just appeared/re-raised
        (arrival, wall-socket, dismissal re-raise - CLAUDE.md decision 4).
        A one-shot pulse, not held open (there is no "approaching" phase to
        hold on to). `reason` names which mechanism raised it (e.g. "room
        scan", "spot changed since dismissal") for the banner text;
        `person_id`/`peak_zone` are not meaningful.
    """

    id: int
    kind: str  # ALERT_KIND_PROXIMITY / ALERT_KIND_NEW_OBJECT
    person_id: object  # None for NEW_OBJECT
    hazard_id: int
    hazard_label: str
    hazard_bbox: tuple
    zone: str  # current zone (PROXIMITY only; RISK_ZONE_NONE for NEW_OBJECT)
    peak_zone: str  # highest zone rank reached during this event's life
    started_at: float
    last_seen_at: float
    ended_at: float = None
    clip_triggered: bool = False
    reason: str = ""  # only meaningful for NEW_OBJECT


@dataclass
class AlertSignal:
    """One state transition an AlertEvent just made, for the caller to react
    to (play a sound, show a banner, maybe start a clip). "opened" and
    "escalated" both mean "tell the parent, right now"; "closed" means the
    event's hysteresis window has elapsed with no re-sighting - it exists so
    a caller COULD react to it (e.g. clearing a banner early) but nothing
    currently does, since the banner already times out on its own via
    ALERT_BANNER_SECONDS.
    """

    event: AlertEvent
    kind: str  # "opened" / "escalated" / "closed"


class AlertManager:
    """Turns score_frame's per-frame per_person dict, plus one-shot
    new-object proposals from HazardMap, into AlertEvents with real
    identity, cooldown, and dedup - see the ALERT_HOLD_SECONDS comment above
    for why a naive "alert every frame a pair is in a zone" or "alert only
    on the none->red edge" design were both rejected, with the measured
    evidence.

    Pure state machine: no I/O, no camera, no audio, no file writes - the
    caller (main()) is responsible for turning returned AlertSignals into an
    actual sound/banner/clip. This split is what makes it testable the same
    way HazardMap is (synthetic in-memory objects, no camera required).
    """

    def __init__(self):
        self._proximity_events: dict[int, AlertEvent] = {}  # keyed by hazard id (2026-11-28)
        self._next_id = 1
        self._last_clip_time = float("-inf")

    def update_proximity(self, per_person: dict, now: float) -> list[AlertSignal]:
        """Call once per frame with score_frame's per_person dict
        ({person_id: (HazardEntry, smoothed_distance, zone)} - already
        narrowed to each live person's NEAREST hazard, same simplification
        the debug connector line already relies on, per the 2026-08-22
        decision log entry: the nearest hazard is always the highest-risk
        one by construction, so no signal is lost by only tracking pairs
        that appear here).

        Returns every AlertSignal this frame produced, in no particular
        order: "opened" for a pair entering a scored zone for the first
        time, "escalated" for a pair reaching a HIGHER zone than it has
        reached so far this event (yellow->orange, orange->red, or opening
        straight into a high zone), "closed" for any event whose pair has
        gone unseen in a scored zone for more than ALERT_HOLD_SECONDS.
        De-escalation (red->orange while still within the hold window) and
        an unchanged/lower re-sighting update the event's bookkeeping
        (last_seen_at, current bbox/zone) silently, with no signal - this is
        the hysteresis itself, not a missing case.
        """
        signals: list[AlertSignal] = []

        # 2026-11-28: one event per HAZARD, not per (person, hazard) pair.
        # PersonTracker renumbers the same physical person often (live: one
        # walk-in went #1 -> #2 -> #3 -> #6), and every new number used to
        # open a brand-new event and a fresh alert. For a home monitor the
        # question is "is someone near THIS hazard", so the event follows the
        # hazard; if several people are near it, the closest zone wins and
        # the event records the most recent person id.
        per_hazard: dict[int, tuple] = {}
        for person_id, (hazard, _smoothed, zone) in per_person.items():
            if zone == RISK_ZONE_NONE:
                continue
            best = per_hazard.get(hazard.id)
            if best is None or zone_rank(zone) > zone_rank(best[2]):
                per_hazard[hazard.id] = (person_id, hazard, zone)

        for person_id, hazard, zone in per_hazard.values():
            key = hazard.id
            event = self._proximity_events.get(key)
            if event is None:
                event = AlertEvent(
                    id=self._next_id, kind=ALERT_KIND_PROXIMITY, person_id=person_id,
                    hazard_id=hazard.id, hazard_label=hazard.label, hazard_bbox=hazard.bbox,
                    zone=zone, peak_zone=zone, started_at=now, last_seen_at=now,
                )
                self._next_id += 1
                self._proximity_events[key] = event
                signals.append(AlertSignal(event=event, kind="opened"))
            else:
                event.hazard_bbox = hazard.bbox
                event.last_seen_at = now
                event.zone = zone
                event.person_id = person_id
                if zone_rank(zone) > zone_rank(event.peak_zone):
                    event.peak_zone = zone
                    signals.append(AlertSignal(event=event, kind="escalated"))

        for key in list(self._proximity_events.keys()):
            event = self._proximity_events[key]
            if now - event.last_seen_at > ALERT_HOLD_SECONDS:
                event.ended_at = now
                del self._proximity_events[key]
                signals.append(AlertSignal(event=event, kind="closed"))

        return signals

    def open_new_object(self, hazard_entry: HazardEntry, reason: str, now: float) -> AlertSignal:
        """A hazard-map arrival/re-raise - always a fresh, one-shot event
        (never matched against a previous one; there is nothing to
        de-duplicate against since HazardMap itself is the source of truth
        for "is this the same physical object").
        """
        event = AlertEvent(
            id=self._next_id, kind=ALERT_KIND_NEW_OBJECT, person_id=None,
            hazard_id=hazard_entry.id, hazard_label=hazard_entry.label, hazard_bbox=hazard_entry.bbox,
            zone=RISK_ZONE_NONE, peak_zone=RISK_ZONE_NONE, reason=reason,
            started_at=now, last_seen_at=now, ended_at=now,
        )
        self._next_id += 1
        return AlertSignal(event=event, kind="opened")

    def should_trigger_clip(self, signal: AlertSignal, now: float) -> bool:
        """CLAUDE.md decision 6: ONLY critical (red) alerts trigger a clip
        save, and only once per event (an event that flickers red/orange
        within its hold window - the exact behaviour ALERT_HOLD_SECONDS was
        measured against - must not produce a second clip). Decide-and-
        commit, like HazardMap.confirm(): calling this marks the event as
        having used its one clip attempt, whether or not
        CLIP_MIN_INTERVAL_SECONDS' global cooldown actually allows the save
        this time. A blocked attempt is deliberately not retried later in
        the same event - the cooldown is a disk-safety backstop, not a
        queue, and an event already sitting in RED has already been
        clip-recorded by definition once this method has run for it.

        `now` is an explicit parameter, like every other method on this
        class and on HazardMap/PersonTracker - kept out of the wall clock so
        the cooldown is exercisable with synthetic time in a test.
        """
        event = signal.event
        if event.kind != ALERT_KIND_PROXIMITY:
            return False
        if signal.kind not in ("opened", "escalated"):
            return False
        if event.peak_zone != "red":
            return False
        if event.clip_triggered:
            return False
        event.clip_triggered = True
        if now - self._last_clip_time < CLIP_MIN_INTERVAL_SECONDS:
            return False
        self._last_clip_time = now
        return True


def new_object_alert_suppressed_by_person(hazard_entry: HazardEntry, person_boxes) -> bool:
    """True if a live person's body covers enough of this entry's own bbox
    (per person_occludes' padded, alert-strength test) that announcing it as
    "hazard detected" would really be announcing the person, not a new
    object.

    Live test, 2026-09-12: a parent heard "hazard detected" the instant
    their child walked into frame - TWICE the same day, since the first
    attempt at this function (and the absence-counting/fingerprint-reraise
    guards next to it) all reused the same PERSON_OVERLAP_THRESHOLD (0.3)
    generate_scan_candidates uses to decide whether to even PROPOSE a
    candidate - a bar tuned for a human reviewing a queue, not for deciding
    whether to interrupt with a sound. See person_occludes' comment for the
    stricter, padded replacement now used here instead.

    This remains a final, unconditional backstop at the one place every
    "new object" alert - regardless of origin (room scan, dismissed
    re-raise, named oven/microwave/fridge detection, wall socket, several of
    which have no person-awareness at all upstream) - has to pass through
    (enqueue_and_maybe_alert), rather than something to trust only for one
    origin.

    `person_boxes` should be THIS frame's live YOLO detections - the same
    ones score_frame/proximity already trust - not a stale or averaged set.
    """
    return person_occludes(hazard_entry.bbox, person_boxes)


# Cross-signal severity ranking used by AlertArbiter to pick the most
# important of several signals competing inside one pacing window (Shaked,
# 2026-08-26). Higher number = more urgent. Exactly the three tiers from
# CLAUDE.md decision 4/6's own alert vocabulary - immediate danger, getting
# close, a newly noticed hazard - not a made-up scale.
ALERT_PRIORITY_RED = 3
ALERT_PRIORITY_GETTING_CLOSE = 2
ALERT_PRIORITY_NEW_OBJECT = 1


def alert_priority(signal: AlertSignal) -> int:
    event = signal.event
    if event.kind == ALERT_KIND_PROXIMITY:
        return ALERT_PRIORITY_RED if event.zone == "red" else ALERT_PRIORITY_GETTING_CLOSE
    return ALERT_PRIORITY_NEW_OBJECT


class AlertArbiter:
    """Global pacing gate in front of the actual voice/banner output -
    AlertManager still decides WHETHER a hazard's proximity state
    genuinely changed (opened/escalated/closed, with its own per-pair
    hysteresis); this decides whether THIS PARTICULAR MOMENT is when the
    parent should actually be interrupted about it. See
    GLOBAL_ALERT_MIN_INTERVAL_SECONDS' comment for the live-test evidence
    this was built from.

    RED is exempt from the pacing entirely (Shaked, 2026-08-26: immediate
    danger must never wait its turn, and it also always clears out anything
    currently held - a stale "getting close" is not worth surprise-firing
    right after a RED interrupt). Everything else is capped at one spoken
    alert per GLOBAL_ALERT_MIN_INTERVAL_SECONDS: whichever candidate is
    HIGHEST PRIORITY (ties broken toward the most recent) during a blocked
    window wins once the window reopens, rather than whichever happened to
    arrive first chronologically - lower-priority alternatives seen during
    that window are dropped, not queued for later.

    Pure state, no I/O - testable the same way AlertManager is.
    """

    def __init__(self):
        self._last_voiced_at = float("-inf")
        self._held: AlertSignal = None

    def offer(self, signal: AlertSignal, now: float):
        """Call for every 'opened'/'escalated' signal ('closed' signals
        never reach here - callers already skip those before voicing
        anything). Returns the AlertSignal to voice right now (which may be
        THIS signal, or a higher-priority one that was already being held),
        or None if this signal was held back to respect the pacing window -
        in which case the caller must still call poll() every frame so a
        held signal isn't lost forever if nothing newer arrives to trigger
        this method again.
        """
        if alert_priority(signal) == ALERT_PRIORITY_RED:
            self._held = None
            self._last_voiced_at = now
            return signal

        if now - self._last_voiced_at >= GLOBAL_ALERT_MIN_INTERVAL_SECONDS:
            winner = signal
            if self._held is not None and alert_priority(self._held) > alert_priority(signal):
                winner = self._held
            self._held = None
            self._last_voiced_at = now
            return winner

        if self._held is None or alert_priority(signal) >= alert_priority(self._held):
            self._held = signal
        return None

    def poll(self, now: float):
        """Call once per frame. Releases a held-back signal once the pacing
        window has elapsed, if nothing has already claimed it via offer().
        """
        if self._held is not None and now - self._last_voiced_at >= GLOBAL_ALERT_MIN_INTERVAL_SECONDS:
            winner = self._held
            self._held = None
            self._last_voiced_at = now
            return winner
        return None


def audio_for_signal(signal: AlertSignal):
    """Which pre-recorded voice clip (if any) a signal should play, per
    CLAUDE.md decision 4's three-clip set. "closed" signals never speak -
    hysteresis ending is bookkeeping, not something worth interrupting a
    parent for.
    """
    event = signal.event
    if signal.kind == "closed":
        return None
    if event.kind == ALERT_KIND_NEW_OBJECT:
        return AUDIO_HAZARD_DETECTED
    if event.zone == "red":
        return AUDIO_IMMEDIATE_DANGER
    if event.zone in ("yellow", "orange"):
        return AUDIO_BABY_GETTING_CLOSE
    return None


def banner_text_for_signal(signal: AlertSignal) -> str:
    event = signal.event
    if event.kind == ALERT_KIND_NEW_OBJECT:
        return f"New object detected ({event.reason}): {event.hazard_label}"
    return f"RISK {event.zone.upper()}: {event.hazard_label} approaching (person #{event.person_id})"


class AlertDispatcher:
    """The single path from "AlertManager produced a signal" to "the parent
    was told about it, and it was persisted."

    Extracted out of main()'s closures in Phase 7 (2026-08-28). This is the
    Phase 6 debt named in docs/phase-writeups/phase-6.md and re-logged in
    docs/decision-log.md's Phase 7 kickoff entry - it is deliberately a
    refactor with NO behaviour change, and the tests that guard it care about
    exactly that.

    Why it exists, stated plainly, because the reason is a real bug and not a
    style preference: Phase 6 originally persisted alerts at ONE of speak()'s
    two call sites. AlertArbiter.offer() either voices a signal immediately or
    HOLDS it behind the GLOBAL_ALERT_MIN_INTERVAL_SECONDS pacing window, and a
    held signal is released later by a separate poll() call in the frame loop.
    The poll() release path spoke and bannered to the parent without recording
    anything, so roughly half of one real session's voiced alerts never reached
    the database (docs/decision-log.md, 2026-08-28 "Phase 6 live test").

    The fix at the time moved the record() call INSIDE speak(), which closed
    the bug. What it could not close was the testability gap: speak(), offer()
    and poll() were all closures over main()'s locals, so the invariant
    "everything voiced is also recorded" could only be verified by reading
    main() or by running a camera. Phase 6's own write-up called that
    reasoning "correct as far as it goes but incomplete" and named this
    extraction as the remedy. This class is that remedy - the same three
    functions, now constructible in a test with a real AlertArbiter and a real
    (or spy) recorder, with no camera and no import of main().

    Ownership note: this owns the VOICING path only. Clip triggering
    deliberately stays in main(), because it is intentionally NOT gated by the
    arbiter - a critical moment is worth recording even on a frame where we
    chose not to re-announce it audibly, and should_trigger_clip() has its own
    independent once-per-event/30s-cooldown gate. Folding it in here would
    couple two things Phase 5 deliberately kept separate.
    """

    def __init__(self, arbiter: AlertArbiter, audio_player=None, event_recorder=None,
                 banner_seconds: float = ALERT_BANNER_SECONDS, clock=time.monotonic):
        """`event_recorder` is anything with a .record(signal) method - in
        production it is backend/persistence.py's EventWriter, and it is None
        when --disable-persistence was passed (main() already resolves
        EventWriter-or-None once, so passing it straight through keeps one
        source of truth rather than a second `if persistence_enabled` that
        could drift out of agreement with the first).

        `clock` is injectable for the same reason AlertManager/HazardMap take
        an explicit `now`: the banner's expiry is real elapsed time, and a test
        should not have to sleep to exercise it. It defaults to
        time.monotonic, matching what the extracted raise_alert() called
        directly - note this is deliberately NOT the `now` passed to
        offer()/poll(), preserving the pre-extraction behaviour exactly.
        """
        self._arbiter = arbiter
        self._audio_player = audio_player
        self._event_recorder = event_recorder
        self._banner_seconds = banner_seconds
        self._clock = clock
        self.banner_text = None
        self.banner_until = 0.0
        # ALERT_SPEAK_SETTLE_SECONDS collection window, sitting in FRONT of
        # the arbiter - see that constant's comment for why. At most one
        # signal is ever "collecting" here: nothing new starts a collection
        # while one is already open (a competing signal either replaces it,
        # if higher priority, or is itself recorded silently and dropped -
        # see _join_collection).
        self._collecting_signal = None
        self._collect_until = None
        # Which of the three pre-recorded clips (if any) belongs to the
        # CURRENTLY active banner - set alongside banner_text/banner_until in
        # speak(), read back through current_clip() below. Rebuilt
        # 2026-09-11/12 (Phase 8 iPad+web audio) so a remote UI can play the
        # SAME sound this Mac's speaker plays, sourced from the one place
        # that already decides it (audio_for_signal), rather than the UI
        # guessing from risk.zone - which would miss the "new object
        # appeared" case entirely (it can fire with nobody near anything)
        # and would need reimplementing this exact mapping a second time,
        # at risk of drift.
        self.banner_clip = None

    def speak(self, signal: AlertSignal) -> None:
        """The ONE choke point where a parent is actually told something.

        Audio, on-screen banner and persistence all happen here together, on
        purpose: CLAUDE.md decision 3's persistence scope is "persist exactly
        what the parent was actually told," and this method IS the telling. Any
        future third caller gets persistence for free instead of having to
        remember it - which is the entire structural point of the extraction.
        """
        audio_name = audio_for_signal(signal)
        if audio_name is not None and self._audio_player is not None:
            self._audio_player.play(audio_name)
        # Recorded even when audio_name is None (a "closed" signal, per
        # audio_for_signal's docstring, still gets a banner via
        # banner_text_for_signal below but plays no sound) - current_clip()
        # must report "nothing to play" in exactly that case, not the
        # PREVIOUS alert's clip left dangling from an earlier speak() call.
        self.banner_clip = audio_name
        text = banner_text_for_signal(signal)
        # Kept as a print rather than a logger: the terminal's "ALERT:" lines
        # are the evidence trail every live test in this project has been
        # verified against (docs/decision-log.md cross-checks them against DB
        # rows character-for-character). Changing this format breaks that.
        print(f"ALERT: {text}")
        self.banner_text = text
        self.banner_until = self._clock() + self._banner_seconds
        if self._event_recorder is not None:
            self._event_recorder.record(signal)

    def _record_silently(self, signal: AlertSignal) -> None:
        """A signal that lost to a higher-priority one during collection, or
        that RED preempted outright - persisted (Shaked, 2026-09-12: reversed
        the original "drop it entirely" call from earlier the same day - a
        real escalation that got cut off by something more urgent elsewhere
        should still leave a trace in the event history) but never spoken and
        never bannered.
        """
        if self._event_recorder is not None:
            self._event_recorder.record(signal)

    def _flush_collection(self, now: float) -> None:
        """If the collection window has closed with nothing further to
        preempt it, submit its winner to the arbiter (exactly as offer()
        submitted every signal before this collection stage existed) and
        speak it immediately if the arbiter approves. Called at the top of
        every method below that takes a `now`, so a submission or speak
        never waits on a fresh signal to trigger it - in production that's
        every frame via poll(), well inside ALERT_SPEAK_SETTLE_SECONDS of the
        deadline.
        """
        if self._collecting_signal is not None and now >= self._collect_until:
            winner = self._collecting_signal
            self._collecting_signal = None
            self._collect_until = None
            voiced = self._arbiter.offer(winner, now)
            if voiced is not None:
                self.speak(voiced)
            # else: the arbiter's OWN pacing window is still closed for a
            # different reason - it now holds `winner` internally, same as
            # it always has, and poll() below releases it later unchanged.

    def _join_collection(self, signal: AlertSignal, now: float) -> None:
        """A non-RED signal joins whatever collection window is currently
        open, or starts a new one. Only the highest-priority signal seen
        during a window is ever submitted onward - see ALERT_SPEAK_SETTLE_
        SECONDS' comment for why this exists: two DIFFERENT non-RED signals
        (e.g. "baby getting close" and "hazard detected") arriving a moment
        apart were previously both eventually voiced, a few seconds apart,
        because each is approved by a SEPARATE arbiter pacing window - this
        stage runs BEFORE the arbiter ever sees either of them, so only the
        more urgent one is ever submitted at all.
        """
        if self._collecting_signal is None:
            self._collecting_signal = signal
            self._collect_until = now + ALERT_SPEAK_SETTLE_SECONDS
        elif alert_priority(signal) > alert_priority(self._collecting_signal):
            self._record_silently(self._collecting_signal)
            self._collecting_signal = signal
        else:
            self._record_silently(signal)

    def offer(self, signal: AlertSignal, now: float):
        """A freshly-produced signal. RED bypasses collection entirely - it
        cancels (silently records, never speaks) whatever was still
        collecting, then goes straight to the arbiter and speaks immediately
        if approved, exactly as before this collection stage existed. A
        non-RED signal joins the collection window instead - see
        _join_collection - and is only submitted to the arbiter once that
        window closes with nothing higher-priority still competing.

        Returns the signal the arbiter actually voiced this call for a RED
        signal, or None for a non-RED one (it never speaks synchronously
        within offer() any more - mostly used by tests).
        """
        self._flush_collection(now)
        if alert_priority(signal) == ALERT_PRIORITY_RED:
            if self._collecting_signal is not None:
                self._record_silently(self._collecting_signal)
                self._collecting_signal = None
                self._collect_until = None
            voiced = self._arbiter.offer(signal, now)
            if voiced is not None:
                self.speak(voiced)
            return voiced
        self._join_collection(signal, now)
        return None

    def poll(self, now: float):
        """Call once per frame. Flushes this dispatcher's own collection
        window (see _flush_collection) and releases a signal the ARBITER's
        pacing window held back (always non-RED - see AlertArbiter.offer(),
        which only ever populates _held on a non-RED signal), speaking it
        immediately. THIS release path is the one that was silently
        unpersisted before the Phase 6 fix.
        """
        self._flush_collection(now)
        held = self._arbiter.poll(now)
        if held is not None:
            self.speak(held)
        return held

    def _banner_active(self, now: float) -> bool:
        """The one boolean both banner() and current_clip() key off, so they
        can never disagree about whether the banner has expired - factored
        out rather than duplicated when current_clip() was added.
        """
        return self.banner_text is not None and now < self.banner_until

    def banner(self, now: float) -> tuple:
        """(text, active) for the current moment - the debug overlay and
        /risk_status's `alert` field read the same state through this one
        accessor, so the pixels and the JSON can never disagree about what the
        parent is currently being shown. Signature UNCHANGED by the
        current_clip() addition - two existing call sites in main() and four
        existing tests unpack this as a 2-tuple. Also flushes the collection
        window (see _flush_collection) so a caller who reads banner() without
        ever calling poll() first still sees a winner that has come due.
        """
        self._flush_collection(now)
        return self.banner_text, self._banner_active(now)

    def current_clip(self, now: float):
        """Which pre-recorded clip (if any) belongs to the banner that is
        active RIGHT NOW - None once the banner expires, even though
        banner_clip itself is left set (harmless; _banner_active(now) gates
        it here exactly as it gates `active` in banner() above, so the two
        can never disagree about what's "current" either). Flushes the
        collection window first, same reason as banner() above.

        For the Phase 8 iPad+web audio alert: a remote UI can play the SAME
        sound this Mac's speaker just played, without re-deriving the
        mapping from risk.zone (which would miss the "new object appeared"
        alert kind, and would duplicate a rule that already lives in
        audio_for_signal - see the module docstring there).
        """
        self._flush_collection(now)
        return self.banner_clip if self._banner_active(now) else None


class RollingBuffer:
    """CLAUDE.md decision 6's "last ~5 seconds always in memory," JPEG-
    encoded rather than raw - see ROLLING_BUFFER_JPEG_QUALITY's comment for
    the measured memory tradeoff (~15MB vs. ~467MB for 5s at full 1080p).
    Frames are appended AFTER hazard/person boxes are drawn but BEFORE any
    diagnostic overlay (FPS, model config, risk readout, connector line) -
    CLAUDE.md decision 1: boxes are product, diagnostics are pixels that
    must never reach a served frame. main() enforces the ordering; this
    class just stores whatever numpy array it's given.
    """

    def __init__(self, fps: float, seconds: float = ROLLING_BUFFER_SECONDS, quality: int = ROLLING_BUFFER_JPEG_QUALITY):
        maxlen = max(1, round(fps * seconds))
        self._frames: deque[tuple[float, "np.ndarray"]] = deque(maxlen=maxlen)
        self._quality = quality

    def __len__(self) -> int:
        return len(self._frames)

    def append(self, frame, timestamp: float):
        """Encode and store `frame`. Returns the encoded JPEG bytes (so the
        caller can hand the same encoding straight to ClipRecorder's live
        tail instead of re-encoding), or None if encoding failed.
        """
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        if not ok:
            return None
        self._frames.append((timestamp, encoded))
        return encoded

    def snapshot(self) -> list[tuple[float, "np.ndarray"]]:
        """A plain-list copy of what's currently buffered. A copy, not a
        live view, because ClipRecorder keeps appending its own post-trigger
        tail onto the snapshot while this deque keeps rolling forward for
        the NEXT possible trigger - the two must not alias.
        """
        return list(self._frames)


class ClipRecorder:
    """CLAUDE.md decision 6: on a critical alert, stitch the rolling
    buffer's preceding ~5s plus ~2s of live tail into a saved clip file.

    Encoding+writing measured at ~130-200ms for a 7s clip
    (docs/decision-log.md, 2026-08-22 Phase 5 entry) - done inline in the
    frame loop that is 2-3 whole frame budgets at 15 FPS, a visible hitch
    exactly like the thing Phase 4's crisis was about. Writing therefore
    runs on a background thread (see poll()); this class's own bookkeeping
    (which clips are mid-tail, when their tail completes) is plain
    synchronous state, deliberately kept separate from the threaded part so
    it stays testable without spawning real threads.
    """

    def __init__(
        self, output_dir: str, fps: float, tail_seconds: float = CLIP_TAIL_SECONDS,
        on_write_complete=None,
    ):
        self._output_dir = output_dir
        self._fps = fps
        self._tail_seconds = tail_seconds
        self._pending: list[dict] = []
        # Phase 6 (backend-agent): optional hook, called as
        # on_write_complete(path, event, success, frame_count) once a
        # background write actually finishes - NOT called on the main frame
        # loop thread, see write_clip()'s on_complete parameter and
        # backend/persistence.py's module docstring for the threading note
        # this exists to satisfy. Trigger/tail timing above is unchanged;
        # this is purely additive bookkeeping.
        self._on_write_complete = on_write_complete
        os.makedirs(output_dir, exist_ok=True)

    def trigger(self, buffer_snapshot: list, event: AlertEvent, now: float) -> None:
        """Start a tail capture: `buffer_snapshot` is the pre-trigger ~5s
        already pulled from RollingBuffer.snapshot(). The caller keeps
        calling add_tail_frame() every subsequent frame until poll() reports
        the tail window has elapsed.
        """
        self._pending.append({
            "frames": list(buffer_snapshot),
            "event": event,
            "deadline": now + self._tail_seconds,
        })

    def add_tail_frame(self, encoded_jpeg, timestamp: float) -> None:
        for record in self._pending:
            if timestamp <= record["deadline"]:
                record["frames"].append((timestamp, encoded_jpeg))

    def poll(self, now: float) -> list[tuple[str, AlertEvent]]:
        """Call once per frame. Finalizes (spawns a background write thread
        for) any pending recording whose tail window has elapsed. Returns
        (path, event) pairs for clips just started this call - the path is
        known immediately even though the file itself is written
        asynchronously; `event` is the triggering AlertEvent (Phase 6:
        callers use it to link a persisted clip row to its event - see
        backend/persistence.py's insert_pending_clip).
        """
        ready = [r for r in self._pending if now >= r["deadline"]]
        self._pending = [r for r in self._pending if now < r["deadline"]]
        results = []
        for record in ready:
            path = self._start_write(record)
            results.append((path, record["event"]))
        return results

    def _start_write(self, record: dict) -> str:
        event = record["event"]
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"{timestamp}_event{event.id}_{event.hazard_label}.mp4"
        path = os.path.join(self._output_dir, filename)
        jpeg_frames = [buf for _, buf in record["frames"]]

        def _completion(success: bool, frame_count: int) -> None:
            if self._on_write_complete is not None:
                self._on_write_complete(path, event, success, frame_count)

        thread = threading.Thread(
            target=write_clip, args=(path, jpeg_frames, self._fps),
            kwargs={"on_complete": _completion}, daemon=True,
        )
        thread.start()
        return path


def write_clip(path: str, jpeg_frames: list, fps: float, on_complete=None) -> bool:
    """Decode a list of JPEG-encoded frames and write them out as one mp4.
    A module-level function (not a ClipRecorder method) specifically so it
    can be called directly and synchronously in a test - ClipRecorder always
    calls it on a background thread, but the encode/decode/write logic
    itself has no thread-only behaviour worth hiding from a test.

    Tries CLIP_FOURCC_PRIMARY (avc1/H.264) first, falls back to
    CLIP_FOURCC_FALLBACK (mp4v) if the platform's OpenCV build can't open an
    avc1 writer - see CLIP_FOURCC_PRIMARY's comment for the measured
    size/cost tradeoff. Returns True if a clip was actually written.

    `on_complete`, if given, is called exactly once, on every exit path
    (including every failure path below), as `on_complete(success:
    bool, frame_count: int)` - Phase 6 (backend-agent) uses this to record
    write_status/frame_count once the write actually finishes, from
    whichever thread this function happens to run on (ClipRecorder always
    calls it on a background thread; direct/synchronous test calls get the
    callback invoked synchronously instead). frame_count is 0 for every
    failure path, `written` on success.
    """
    if not jpeg_frames:
        print(f"Warning: no frames to write for {path} - skipping.")
        if on_complete is not None:
            on_complete(False, 0)
        return False
    first = cv2.imdecode(jpeg_frames[0], cv2.IMREAD_COLOR)
    if first is None:
        print(f"Warning: could not decode first frame for {path} - skipping.")
        if on_complete is not None:
            on_complete(False, 0)
        return False
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*CLIP_FOURCC_PRIMARY), fps, (width, height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*CLIP_FOURCC_FALLBACK), fps, (width, height))
    if not writer.isOpened():
        print(f"Warning: VideoWriter failed to open for {path} (tried {CLIP_FOURCC_PRIMARY} and {CLIP_FOURCC_FALLBACK}).")
        if on_complete is not None:
            on_complete(False, 0)
        return False
    written = 0
    for buf in jpeg_frames:
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None:
            writer.write(img)
            written += 1
    writer.release()
    print(f"Clip saved: {path} ({written}/{len(jpeg_frames)} frames)")
    if on_complete is not None:
        on_complete(True, written)
    return True


class AudioPlayer:
    """Fire-and-forget voice-clip playback via macOS's built-in `afplay`,
    launched with subprocess.Popen (NOT subprocess.run/.call - measured,
    docs/decision-log.md 2026-08-22 Phase 5 entry: run() blocked for ~1.9s
    on a 1.0s clip, which at 15 FPS is ~29 dropped frames and would
    reproduce Phase 4's FPS-collapse crisis for every single alert. Popen's
    OWN call cost was measured at 2-5ms, ~4-7% of one frame's 66.7ms budget,
    with zero frames over budget in a simulated loop firing sounds
    mid-frame). AppKit's NSSound was also measured and rejected: its
    .play() call itself cost up to 112ms, over one full frame budget on its
    own.

    This class's non-blocking property was verified by direct measurement
    (a real, reproducible script), not by an automated regression test in
    test_risk_engine.py - deliberately, so the test suite stays fast and
    silent rather than launching real audio playback on every run. This
    mirrors how ROLLING_WINDOW_SIZE/SCAN_CONSECUTIVE_SCANS_REQUIRED are
    flagged in-code as measured-or-not-yet rather than silently assumed;
    what IS unit-tested here is the missing-file path, which is pure logic.
    """

    def __init__(self, audio_dir: str):
        self._audio_dir = audio_dir
        self._warned: set[str] = set()

    def play(self, filename: str) -> None:
        path = os.path.join(self._audio_dir, filename)
        if not os.path.isfile(path):
            if filename not in self._warned:
                print(f"Warning: audio clip not found, skipping playback: {path}")
                self._warned.add(filename)
            return
        try:
            subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            if filename not in self._warned:
                print(f"Warning: could not launch afplay for {path}: {exc}")
                self._warned.add(filename)


# --- CLI parsing -------------------------------------------------------------


def parse_seed_hazard(raw: str) -> tuple[float, float, float, float, str]:
    """Parse one `--seed-hazard x,y,w,h,label` value into an (x1, y1, x2,
    y2, label) tuple in pixel coordinates of the capture resolution. `label`
    is everything after the fourth comma, taken verbatim.
    """
    parts = raw.split(",", 4)
    if len(parts) != 5:
        raise argparse.ArgumentTypeError(
            f"--seed-hazard must be 'x,y,w,h,label' (5 comma-separated values), got {raw!r}"
        )
    x_str, y_str, w_str, h_str, label = parts
    try:
        x, y, w, h = (float(x_str), float(y_str), float(w_str), float(h_str))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--seed-hazard x,y,w,h must all be numbers, got {raw!r} ({exc})")
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError(f"--seed-hazard label is empty in {raw!r}")
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"--seed-hazard w,h must both be positive, got {raw!r}")
    return (x, y, x + w, y + h, label)


# --- overlay drawing ---------------------------------------------------------


def draw_label(image, text: str, origin: tuple[int, int], color) -> None:
    for c, thickness in ((OVERLAY_OUTLINE, 3), (color, 1)):
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, thickness)


# cv2.putText's origin is the text BASELINE, not a bounding-box corner -
# glyphs are drawn extending UPWARD from it. A label positioned "N px above"
# an anchor near the top of the frame (e.g. a hazard box's top edge, or a
# person box's) therefore has an origin - and so nearly all of its own
# pixels - off-canvas, making it invisible. Reported live, 2026-08-26 (a
# follow-up to the same day's white-outline fix): "still can't see some of
# the white marks... make sure it doesn't disappear above or below the
# screen." Confirmed directly against the recording: multiple hazard boxes
# near the top of frame had visibly missing top borders AND missing state
# labels in the same frame.
LABEL_TOP_CLEARANCE = 14


def label_anchor_y(anchor_y: int, frame_height: int, above_offset: int, below_offset: int) -> int:
    """Pick a y-coordinate for a label normally drawn `above_offset` px
    above `anchor_y`, flipped to `below_offset` px below it instead if
    there isn't enough room above (see LABEL_TOP_CLEARANCE) - rather than
    clamping to y=0, which is where the invisible-label bug came from in
    the first place. The flipped position is also clamped against the
    frame's bottom edge, so a label is never placed off-canvas on either
    side.
    """
    if anchor_y - above_offset >= LABEL_TOP_CLEARANCE:
        return anchor_y - above_offset
    return min(frame_height - 1, anchor_y + below_offset)


def hazard_box_color(entry: HazardEntry):
    if entry.state == HAZARD_STATE_PENDING:
        return PENDING_FIRST_SCAN_BOX_COLOR if entry.is_first_scan else PENDING_ARRIVED_BOX_COLOR
    return HAZARD_STATE_BOX_COLOR[entry.state]


def hazard_state_tag(entry: HazardEntry) -> str:
    if entry.state == HAZARD_STATE_CONFIRMED:
        return "HAZARD"
    if entry.state == HAZARD_STATE_DISMISSED:
        return "DISMISSED"
    return "PENDING" if entry.is_first_scan else "NEW-UNREVIEWED"


def draw_hazard_box(image, entry: HazardEntry, is_review_candidate: bool) -> None:
    # Shaked, 2026-09-12: a dismissed entry stays fully tracked internally
    # (HazardMap still needs its bbox/fingerprint to keep it from being
    # mistaken for a new arrival - decision 4's per-spot dismissal) but is no
    # longer drawn at all - a room with several dismissed items was filling
    # the screen with grey boxes nobody needed to look at. This is the one
    # shared draw call behind the served /video_feed, the local cv2.imshow
    # debug window, AND rolling-buffer/clip snapshots (see its call site in
    # main()), so skipping it here hides dismissed boxes from all three at
    # once, consistently.
    if entry.state == HAZARD_STATE_DISMISSED:
        return
    x1, y1, x2, y2 = (int(round(v)) for v in entry.bbox)
    frame_height, frame_width = image.shape[:2]
    color = hazard_box_color(entry)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    if is_review_candidate:
        # An extra white outline so "this is the one awaiting your h/n
        # keypress right now" is unmistakable from any other pending box.
        # Drawn with a dark halo first (same two-pass technique draw_label
        # already uses for text) - a bare 1px white line with nothing behind
        # it disappears against a light background (the water heater, the
        # tile floor) and against video compression, which was reported
        # live 2026-08-22 ("couldn't see the white lines") and confirmed by
        # reading this exact code: unlike every text label in this file,
        # this rectangle had no halo.
        #
        # Coordinates are clamped to the frame's own bounds (not just
        # offset by -2/+2) - a box near any edge would otherwise have this
        # OUTWARD-expanding outline push part of itself off-canvas, drawing
        # nothing for that side (reported live 2026-08-26: boxes near the
        # top of frame had visibly missing top borders).
        ox1, oy1 = max(0, x1 - 2), max(0, y1 - 2)
        ox2, oy2 = min(frame_width - 1, x2 + 2), min(frame_height - 1, y2 + 2)
        cv2.rectangle(image, (ox1, oy1), (ox2, oy2), OVERLAY_OUTLINE, 3)
        cv2.rectangle(image, (ox1, oy1), (ox2, oy2), REVIEW_CANDIDATE_OUTLINE_COLOR, 1)
    label_y = label_anchor_y(y1, frame_height, above_offset=8, below_offset=16)
    draw_label(image, f"[{hazard_state_tag(entry)}] {entry.label}", (x1, label_y), color)


DEBUG_ID_COLOR = (255, 255, 255)  # white (BGR)


def draw_debug_ids(image, hazard_map: "HazardMap") -> None:
    """LOCAL debug window only (2026-11-28): label every hazard-map entry
    with its internal id ("#18"), the number the terminal log uses, so a log
    line can be matched to a box. Dismissed entries aren't drawn on the
    served frame at all, so here they get a thin grey outline too - they're
    exactly the ones whose re-raises need diagnosing. Never called on the
    served /video_feed frame (CLAUDE.md decision 1: diagnostics stay off the
    served picture).
    """
    frame_height = image.shape[0]
    for entry in hazard_map.entries:
        x1, y1, x2, y2 = (int(round(v)) for v in entry.bbox)
        if entry.state == HAZARD_STATE_DISMISSED:
            cv2.rectangle(image, (x1, y1), (x2, y2), HAZARD_STATE_BOX_COLOR[HAZARD_STATE_DISMISSED], 1)
            text = f"#{entry.id} dismissed"
        else:
            text = f"#{entry.id}"
        y = min(frame_height - 4, y2 + 16)
        draw_label(image, text, (x1, y), DEBUG_ID_COLOR)


def draw_person_box(image, person: PersonEntry) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in person.bbox)
    frame_height = image.shape[0]
    cv2.rectangle(image, (x1, y1), (x2, y2), PERSON_BOX_COLOR, 2)
    label_y = label_anchor_y(y1, frame_height, above_offset=8, below_offset=16)
    draw_label(image, f"person #{person.id}", (x1, label_y), PERSON_BOX_COLOR)


def draw_connector(image, person: PersonEntry, hazard: HazardEntry, zone: str) -> None:
    p_center = tuple(int(round(v)) for v in bbox_center(person.bbox))
    h_center = tuple(int(round(v)) for v in bbox_center(hazard.bbox))
    cv2.line(image, p_center, h_center, ZONE_COLORS.get(zone, ZONE_COLORS[RISK_ZONE_NONE]), 2)


def review_candidate_label(position: int, total: int) -> str:
    """Text shown ON the box currently awaiting a decision - 1-based, since
    that's how a parent would count. `total` is the current queue length
    (the queue is live and can grow while a decision is pending, so this is
    NOT a fixed "N of a startup batch" count).
    """
    return f"REVIEW {position}/{total} - h=hazard n=not a hazard"


def hazard_counts(hazard_map: HazardMap) -> dict:
    """The four-way breakdown of hazard_map.entries by state (plus
    is_first_scan for PENDING), shared by draw_risk_readout's local debug
    overlay and build_risk_status's `/risk_status` JSON (Phase 7) - factored
    out so the two representations of the same count cannot drift apart, per
    the Phase 7 brief. Keys match build_risk_status's `hazard_counts` object
    exactly.
    """
    n_confirmed = sum(1 for e in hazard_map.entries if e.state == HAZARD_STATE_CONFIRMED)
    n_pending_first = sum(
        1 for e in hazard_map.entries if e.state == HAZARD_STATE_PENDING and e.is_first_scan
    )
    n_pending_new = sum(
        1 for e in hazard_map.entries if e.state == HAZARD_STATE_PENDING and not e.is_first_scan
    )
    n_dismissed = sum(1 for e in hazard_map.entries if e.state == HAZARD_STATE_DISMISSED)
    return {
        "total": len(hazard_map.entries),
        "confirmed": n_confirmed,
        "pending_first_scan": n_pending_first,
        "pending_new": n_pending_new,
        "dismissed": n_dismissed,
    }


def draw_risk_readout(image, frame_risk: dict, hazard_map: HazardMap, review_queue: ReviewQueue) -> None:
    zone = frame_risk["zone"]
    if zone == RISK_ZONE_NONE or frame_risk["person_id"] is None:
        risk_text = "RISK: none (no person-hazard pair in a scored zone)"
    else:
        risk_text = (
            f"RISK: {zone.upper()}  person #{frame_risk['person_id']} vs "
            f"{frame_risk['hazard_label']}  (normalized dist {frame_risk['value']:.2f})"
        )
    draw_overlay_line(image, risk_text, 3)

    counts = hazard_counts(hazard_map)
    draw_overlay_line(
        image,
        f"Hazard map: {counts['total']} entries ({counts['confirmed']} confirmed, "
        f"{counts['pending_first_scan']} pending/first-scan, {counts['pending_new']} pending/NEW [alerts], "
        f"{counts['dismissed']} dismissed)  |  review queue: {len(review_queue)}",
        4,
    )


# --- Phase 7: /risk_status JSON payload --------------------------------------


def _bbox_to_list(bbox):
    """None-safe conversion of a bbox tuple (possibly holding numpy float32
    scalars straight out of a YOLO box.xyxy[0] read) to a plain list[float] -
    the JSON-serializable type build_risk_status's docstring/contract
    requires. `bbox` is already a plain Python tuple of floats everywhere in
    this file (see the `tuple(float(v) for v in box.xyxy[0])` conversions in
    main()), but build_risk_status is the boundary to an HTTP JSON response
    read by another codebase (backend-agent's server.py) on another thread -
    it is cheap insurance to convert here explicitly rather than trust every
    upstream call site to have already done it and stay that way forever.
    """
    if bbox is None:
        return None
    return [float(v) for v in bbox]


def build_risk_status(
    *,
    camera_index: int,
    camera_name,
    width: int,
    height: int,
    frame_risk: dict,
    live_persons: list,
    per_person: dict,
    hazard_map: HazardMap,
    review_queue: ReviewQueue,
    alert_text,
    alert_active: bool,
    alert_clip=None,
    smoothed_fps,
    model_name: str,
    imgsz: int,
    conf: float,
    device: str,
    scan_enabled: bool,
    socket_detect_enabled: bool,
    persistence_enabled: bool,
) -> dict:
    """Assembles the exact `/risk_status` JSON payload backend-agent's
    server.py serves as-is (see the Phase 7 API contract in
    docs/decision-log.md and the brief this was built against). Lives here
    rather than in backend/server.py because it reads cv-side objects
    (HazardEntry, PersonEntry, frame_risk) directly - backend/server.py stays
    a pure serving layer that only forwards whatever dict this returns,
    per CLAUDE.md decision 1's "video pipeline vs. control UI are decoupled"
    split.

    Every value returned is a plain JSON-serializable type (str/int/float/
    bool/None/list/dict) - NEVER a numpy scalar (e.g. the float32 values
    living in a bbox tuple straight out of box.xyxy[0]) or a dataclass.
    json.dumps() on a numpy float32 raises TypeError, and that would surface
    as a 500 on the HTTP thread, not here - so every numeric value below is
    explicitly passed through float()/int()/bool(), even where the value is
    already a plain Python type today, as insurance against a future upstream
    change reintroducing a numpy type unnoticed. See
    test_build_risk_status_survives_json_dumps in test_risk_engine.py, which
    is the test that would actually catch a regression here.

    `timestamp` is a FRESH wall-clock read via persistence.now_iso() (see
    that module's docstring) - never a converted time.monotonic() value,
    which has no fixed relationship to a wall-clock date. This matches
    backend/persistence.py's own timestamp convention exactly, so a
    `/risk_status` timestamp and an `events` table timestamp are directly
    comparable by a parent looking at both.
    """
    risk = {
        "zone": frame_risk["zone"],
        "value": None if frame_risk["value"] is None else float(frame_risk["value"]),
        "person_id": None if frame_risk["person_id"] is None else int(frame_risk["person_id"]),
        "hazard_id": None if frame_risk["hazard_id"] is None else int(frame_risk["hazard_id"]),
        "hazard_label": frame_risk["hazard_label"],
        "hazard_bbox": _bbox_to_list(frame_risk["hazard_bbox"]),
    }

    persons = []
    for person in live_persons:
        nearest = per_person.get(person.id)
        if nearest is None:
            nearest_hazard_id, distance, zone = None, None, None
        else:
            hazard, smoothed, zone = nearest
            nearest_hazard_id, distance = int(hazard.id), float(smoothed)
        persons.append({
            "id": int(person.id),
            "bbox": _bbox_to_list(person.bbox),
            "nearest_hazard_id": nearest_hazard_id,
            "distance": distance,
            "zone": zone,
        })

    hazards = []
    for entry in hazard_map.entries:
        hazards.append({
            "id": int(entry.id),
            "label": entry.label,
            "bbox": _bbox_to_list(entry.bbox),
            "state": entry.state,
            "origin": entry.origin,
            "is_first_scan": bool(entry.is_first_scan),
            # CLAUDE.md decision 4's four-state table, read out through the
            # same hazard_alerts_on_approach() the live scoring loop uses
            # (score_frame's alert_eligible_hazards filter in main()) -
            # deliberately NOT reimplemented here, so a served client sees
            # exactly the rule Layer B actually applies, not a second copy of
            # it that could silently diverge.
            "alerts_on_approach": bool(hazard_alerts_on_approach(entry)),
        })

    return {
        "timestamp": now_iso(),
        "camera": {
            "index": int(camera_index),
            "name": camera_name,
            "width": int(width),
            "height": int(height),
        },
        "risk": risk,
        "persons": persons,
        "hazards": hazards,
        "hazard_counts": hazard_counts(hazard_map),
        "review_queue": {
            "length": len(review_queue),
            "current_id": review_queue.current_id(),
            # The real FIFO membership, not a set a client could rebuild from
            # `hazards` - see ReviewQueue.ids() for why those two differ.
            "queue": review_queue.ids(),
        },
        "alert": {
            "text": alert_text,
            "active": bool(alert_active),
            # Which of the three CLAUDE.md decision 4 clips (if any) belongs
            # to THIS alert - so a remote UI (the Phase 8 iPad+web audio
            # path) can play the same sound this Mac's speaker plays, via
            # AlertDispatcher.current_clip(), the same accessor that
            # decided it here. Deliberately not re-derived from risk.zone by
            # any consumer of this field - see current_clip()'s docstring.
            "clip": alert_clip,
        },
        "diagnostics": {
            "fps": None if smoothed_fps is None else float(smoothed_fps),
            "model": model_name,
            "imgsz": int(imgsz),
            "conf": float(conf),
            "device": device,
            "scan_enabled": bool(scan_enabled),
            "socket_detect_enabled": bool(socket_detect_enabled),
            "persistence_enabled": bool(persistence_enabled),
        },
    }


# --- main --------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4: live risk overlay - a per-frame YOLO pass plus a "
        "periodic class-agnostic room scan propose hazard candidates; a human "
        "confirms/dismisses them ('h'/'n'); Layer B scores child proximity "
        "against confirmed hazards and unreviewed new arrivals."
    )
    parser.add_argument("--index", type=int, default=None, help=f"OpenCV camera device index (default: {DEFAULT_CAMERA_INDEX} if neither --index nor --name is given). Ignored if --name is also given.")
    parser.add_argument("--name", type=str, default=None, help="Select the camera by a substring of its device name (e.g. 'Arducam') instead of a numeric index. Wins over --index if both are given.")
    parser.add_argument("--device", type=str, default="mps", help="Inference device: 'mps' (default, Apple GPU) or 'cpu'.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD, help=f"Minimum detection confidence to consider a box (default: {DEFAULT_CONF_THRESHOLD}).")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"YOLO26 weights to run (default: {DEFAULT_MODEL}).")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help=f"Inference resolution (default: {DEFAULT_IMGSZ}).")
    parser.add_argument(
        "--seed-hazard", type=parse_seed_hazard, action="append", default=[], metavar="x,y,w,h,label",
        dest="seed_hazards",
        help="Add a fixed, CONFIRMED hazard-map entry at startup, in pixel coordinates of the ACTUAL "
        "capture resolution. Repeatable. E.g. '--seed-hazard 200,400,300,200,stove'. For deterministic "
        "testing of zone escalation without a real hazard in frame.",
    )
    parser.add_argument(
        "--disable-socket-detect", dest="socket_detect_enabled", action="store_false", default=True,
        help="Turn off the open-vocabulary wall-socket pass entirely (no second model is even loaded).",
    )
    parser.add_argument("--socket-model", type=str, default=DEFAULT_SOCKET_MODEL, help=f"Open-vocabulary weights for wall-socket detection (default: {DEFAULT_SOCKET_MODEL}).")
    parser.add_argument("--socket-prompts", type=str, default=",".join(DEFAULT_SOCKET_PROMPTS), help=f"Comma-separated text prompt(s) for the socket pass (default: {','.join(DEFAULT_SOCKET_PROMPTS)}).")
    parser.add_argument("--socket-conf", type=float, default=DEFAULT_SOCKET_CONF, help=f"Minimum confidence for a socket detection (default: {DEFAULT_SOCKET_CONF}).")
    parser.add_argument("--socket-imgsz", type=int, default=DEFAULT_SOCKET_IMGSZ, help=f"Inference resolution for the socket pass (default: {DEFAULT_SOCKET_IMGSZ}).")
    parser.add_argument("--socket-scan-interval", type=float, default=DEFAULT_SOCKET_SCAN_INTERVAL_SECONDS, help=f"Wall-clock seconds between socket-detection passes (default: {DEFAULT_SOCKET_SCAN_INTERVAL_SECONDS}).")
    parser.add_argument(
        "--disable-scan", dest="scan_enabled", action="store_false", default=True,
        help="Turn off the periodic class-agnostic room scan entirely (no segmentation model is even "
        "loaded) - named-class/socket detection only. CLAUDE.md decision 3 expects this to run "
        "continuously by default; this flag exists mainly for isolating the named-class path.",
    )
    parser.add_argument("--scan-interval", type=float, default=DEFAULT_SCAN_INTERVAL_SECONDS, help=f"Wall-clock seconds between periodic room scans (default: {DEFAULT_SCAN_INTERVAL_SECONDS}).")
    parser.add_argument("--scan-seg-model", type=str, default=DEFAULT_SEG_MODEL, help=f"Class-agnostic segmentation weights for the room scan (default: {DEFAULT_SEG_MODEL}).")
    parser.add_argument("--scan-imgsz", type=int, default=DEFAULT_SEG_IMGSZ, help=f"Inference resolution for the room scan (default: {DEFAULT_SEG_IMGSZ}).")
    parser.add_argument("--clips-dir", type=str, default=DEFAULT_CLIPS_DIR, help=f"Directory saved critical-alert clips are written to, relative to CWD unless absolute (default: {DEFAULT_CLIPS_DIR}).")
    parser.add_argument("--audio-dir", type=str, default=DEFAULT_AUDIO_DIR, help=f"Directory containing the pre-recorded alert voice clips (default: {DEFAULT_AUDIO_DIR}).")
    parser.add_argument(
        "--disable-audio", dest="audio_enabled", action="store_false", default=True,
        help="Turn off voice-clip playback entirely (visual alerts and clip-saving still run).",
    )
    parser.add_argument(
        "--db-path", type=str, default=DEFAULT_DB_PATH,
        help=f"Phase 6: SQLite DB path for event/clip persistence (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--disable-persistence", dest="persistence_enabled", action="store_false", default=True,
        help="Turn off Phase 6 event/clip persistence entirely (no DB writes, no auto-delete sweep) - "
        "for isolating the persistence layer during debugging.",
    )
    parser.add_argument(
        "--sweep-interval", type=float, default=DEFAULT_SWEEP_INTERVAL_SECONDS,
        help=f"Wall-clock seconds between undecided-pending-clip auto-delete sweeps (default: {DEFAULT_SWEEP_INTERVAL_SECONDS}).",
    )
    # Phase 7 (backend-agent's server.py): purely additive. Default False
    # means a plain `python risk_engine.py` run behaves EXACTLY as it did
    # before Phase 7 - no server thread started, no fastapi/uvicorn import
    # attempted (see the guarded import below), same cv2.imshow debug window
    # and h/n keys as always. This flag is the only thing that turns any
    # of that on.
    parser.add_argument(
        "--serve", action="store_true", default=False,
        help="Also start the Phase 7 FastAPI server (MJPEG /video_feed + /risk_status + /events + "
        "/clips) on a background thread, alongside the local cv2.imshow debug window.",
    )
    parser.add_argument(
        "--host", type=str, default="127.0.0.1",
        help="Host/interface the Phase 7 server binds to (default: 127.0.0.1, localhost only). "
        "This default is a DELIBERATE privacy decision (Shaked), not an oversight: the served feed "
        "shows a room with a child in it, plus every saved clip, and there is no authentication yet "
        "in front of it. Phase 8 must decide an auth story before this is ever pointed at 0.0.0.0 or "
        "a LAN-reachable address - do not change this default to widen exposure without that decision "
        "being made first.",
    )
    parser.add_argument(
        "--port", type=int, default=8000,
        help="Port the Phase 7 server binds to (default: 8000). Only meaningful with --serve.",
    )
    args = parser.parse_args()

    socket_prompts = [p.strip() for p in args.socket_prompts.split(",") if p.strip()]
    if args.socket_detect_enabled and not socket_prompts:
        print("Error: --socket-prompts produced no usable prompts.")
        return

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    print(f"Loading {args.model} (imgsz={args.imgsz}) ...")
    model = load_model(args.model, device)
    print("Model loaded.")

    class_name_to_id = {name: idx for idx, name in model.names.items()}
    person_class_id = class_name_to_id.get("person")
    if person_class_id is None:
        print(
            "Error: the loaded model has no 'person' class - CLAUDE.md decision 2 requires person "
            "detection to come from the same single pass as hazards. Refusing to run without it."
        )
        return

    hazard_class_id_to_label: dict[int, str] = {}
    for class_name, hazard_label in HAZARD_LABEL_BY_CLASS_NAME.items():
        class_id = class_name_to_id.get(class_name)
        if class_id is None:
            print(f"Warning: model has no '{class_name}' class - the '{hazard_label}' hazard group will be missing that source class this run.")
            continue
        hazard_class_id_to_label[class_id] = hazard_label

    socket_model = None
    if args.socket_detect_enabled:
        print(f"Loading {args.socket_model} for wall-socket detection (prompts={socket_prompts}) ...")
        socket_model, socket_model_type = load_open_vocab_model(args.socket_model, device, socket_prompts)
        print(f"{args.socket_model} loaded as {socket_model_type}.")
    else:
        print("Socket detection disabled (--disable-socket-detect).")

    scan_model = None
    if args.scan_enabled:
        print(f"Loading {args.scan_seg_model} for the periodic room scan (imgsz={args.scan_imgsz}) ...")
        scan_model = load_seg_weights(FastSAM, args.scan_seg_model, device)
        print(f"{args.scan_seg_model} loaded.")
    else:
        print("Periodic room scan disabled (--disable-scan).")

    try:
        camera = CameraCapture(index=args.index, name=args.name)
    except CameraSelectionError as exc:
        print(str(exc))
        return

    ok, first_frame = camera.verify_startup()
    if not ok:
        print(startup_failure_message(camera.index))
        camera.release()
        return

    height, width = first_frame.shape[:2]
    frame_diagonal = math.hypot(width, height)
    device_label = camera.resolved_name or f"index {camera.index}"
    print(f"Streaming from camera {camera.index} ({device_label}) at {width}x{height}. Press 'q' to quit.")

    # Phase 7: GUARDED, LOCAL import - only touched when --serve is passed,
    # so a normal (non-serving) run of this script never requires fastapi/
    # uvicorn to be installed, matching every other optional dependency in
    # this file (the socket/scan models are likewise skippable via their own
    # --disable-* flags with no import attempted). risk_engine.py already
    # puts ../backend on sys.path for the `from persistence import ...` /
    # `from db import ...` block near the top of this file, so `from server
    # import ...` resolves here regardless of the directory this script was
    # launched from.
    #
    # uvicorn runs on a background DAEMON thread (start_server's job) while
    # THIS function keeps the main thread for the camera loop below - the
    # reverse of the obvious arrangement, and deliberate: cv2.imshow from a
    # non-main thread throws `cv2.error: Unknown C++ exception from OpenCV
    # code` on this machine (Cocoa requires window/UI calls on the main
    # thread), and CLAUDE.md decision 1 explicitly protects this file's local
    # debug window rather than allowing Phase 7 to quietly break it.
    shared = None
    commands = None
    if args.serve:
        from server import CommandQueue, SharedState, start_server  # noqa: E402 (guarded, not module-level)

        shared = SharedState()
        commands = CommandQueue()
        start_server(
            shared, commands, host=args.host, port=args.port,
            db_path=args.db_path, clips_dir=args.clips_dir,
        )
        print(f"Serving on http://{args.host}:{args.port} (video_feed/risk_status/events/clips).")

    hazard_map = HazardMap()
    for x1, y1, x2, y2, label in args.seed_hazards:
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            print(f"Warning: --seed-hazard '{label}' bbox extends outside the {width}x{height} capture frame - added anyway.")
        hazard_map.add_seed((x1, y1, x2, y2), label)
        print(f"Seeded hazard '{label}' (CONFIRMED) at ({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f}).")

    review_queue = ReviewQueue()
    person_tracker = PersonTracker()
    rolling_windows: dict[tuple[int, int], deque] = defaultdict(lambda: deque(maxlen=ROLLING_WINDOW_SIZE))
    # Two witnesses (2026-11-28): the last-quiet-moment picture of the room,
    # and when a person was last tracked (None = never yet this session).
    quiet_ref = QuietReference()
    last_person_seen_at = None

    # Phase 6 (backend-agent): event/clip persistence - see
    # backend/persistence.py's module docstring and
    # docs/decision-log.md's 2026-08-28 "Phase 6 kickoff" entry. Off by
    # default is False (persistence is on unless explicitly disabled) so a
    # normal run always gets a demoable event log without extra flags.
    event_writer = EventWriter(args.db_path) if args.persistence_enabled else None
    if args.persistence_enabled:
        init_db(args.db_path)
        print(f"Persistence enabled - DB: {args.db_path} (run_started_at={event_writer.run_started_at})")
    else:
        print("Persistence disabled (--disable-persistence) - no DB writes, no auto-delete sweep.")
    last_sweep_time = time.monotonic()

    def on_clip_write_complete(path: str, event: "AlertEvent", success: bool, frame_count: int) -> None:
        # Runs on ClipRecorder's background write thread, not the main loop
        # thread - update_clip_write_result() opens its own connection (see
        # backend/persistence.py's threading note), so this is safe to call
        # from here.
        if args.persistence_enabled:
            update_clip_write_result(path, success, frame_count, db_path=args.db_path)

    last_socket_scan_time = time.monotonic() - args.socket_scan_interval
    last_room_scan_time = time.monotonic() - args.scan_interval
    room_scan_index = 0
    # Flips True the moment the first periodic room scan completes - used to
    # tag NAMED-origin proposals as is_first_scan (see the module docstring
    # and HazardEntry.is_first_scan). A coarse proxy for named-class
    # entries specifically (they're evaluated every frame, not on the scan's
    # own cadence) - flagged explicitly, not silently assumed exact.
    first_scan_done = not args.scan_enabled

    # Phase 5: alert lifecycle, rolling buffer, clips, audio - see the
    # AlertManager/RollingBuffer/ClipRecorder/AudioPlayer docstrings for the
    # measured reasoning behind each. rolling_buffer/clip_recorder use
    # DEFAULT_TARGET_FPS (a fixed, measured steady-state number), not the
    # live smoothed_fps, for the reason given on that constant.
    alert_manager = AlertManager()
    alert_arbiter = AlertArbiter()
    audio_player = AudioPlayer(args.audio_dir) if args.audio_enabled else None
    rolling_buffer = RollingBuffer(fps=DEFAULT_TARGET_FPS)
    clip_recorder = ClipRecorder(args.clips_dir, fps=DEFAULT_TARGET_FPS, on_write_complete=on_clip_write_complete)

    # Phase 7 (2026-08-28): the voice/banner/persist wiring that used to live
    # in a speak() closure here is now AlertDispatcher (see its docstring).
    # Behaviour is identical - the extraction exists so the invariant "every
    # signal voiced to the parent is also recorded" can be tested with the
    # real AlertArbiter and a real recorder, without a camera and without
    # duplicating main()'s call sequence into a test. That was Phase 6's own
    # named remedy for the bug that silently dropped roughly half of one live
    # session's alerts. event_writer is already EventWriter-or-None, so it is
    # passed straight through rather than re-testing args.persistence_enabled.
    alert_dispatcher = AlertDispatcher(
        alert_arbiter, audio_player=audio_player, event_recorder=event_writer,
    )

    def handle_alert_signal(signal: AlertSignal, now: float) -> None:
        if signal.kind == "closed":
            return
        # Clip-saving is intentionally NOT gated by the arbiter below: a
        # critical moment is worth recording even on a frame where we chose
        # not to re-announce it audibly because something else just spoke
        # (GLOBAL_ALERT_MIN_INTERVAL_SECONDS) - should_trigger_clip has its
        # own independent once-per-event/30s-cooldown gate already.
        if alert_manager.should_trigger_clip(signal, now):
            clip_recorder.trigger(rolling_buffer.snapshot(), signal.event, now)
            print(f"Critical alert - recording clip for event #{signal.event.id} ({signal.event.hazard_label}).")
        alert_dispatcher.offer(signal, now)

    def enqueue_and_maybe_alert(entry: HazardEntry, alert_reason: str) -> None:
        # Still goes on the review queue either way - a real parent can
        # glance at it and dismiss it in one tap either way (decision 3/4).
        # Only the ALERT is gated below - see
        # new_object_alert_suppressed_by_person's docstring for why.
        review_queue.enqueue(entry.id)
        if entry.is_first_scan:
            return
        if new_object_alert_suppressed_by_person(entry, occlusion_person_boxes):
            return
        now = time.monotonic()
        handle_alert_signal(alert_manager.open_new_object(entry, alert_reason, now), now)

    smoothed_fps = None
    last_frame_time = time.monotonic()
    # Used by the 'n' (dismiss) key handler below so a dismissal on a frame
    # where the camera happened to drop a read still gets a real fingerprint
    # crop, instead of silently no-op'ing until the next successful read.
    last_valid_frame = first_frame

    # Phase 7: the review-queue actions ('h'/'n') factored into their own
    # functions, so the local keyboard handler below and the HTTP command
    # queue (Phase 7's `commands.drain(handlers)`) call the EXACT same code
    # rather than two copies that could drift apart. This was already true
    # in spirit (both paths always meant "call hazard_map.confirm/dismiss +
    # review_queue.advance()") - Phase 7 just gives it one name each instead
    # of leaving it inlined at the one call site it used to have.
    #
    # Each takes an entry_id (Phase 7's HTTP handlers act on a specific id a
    # client saw in a `/risk_status` response, which may be stale by the time
    # the request arrives) and only acts if that id is still the CURRENT
    # review candidate - the review queue is strictly FIFO by design (Layer
    # A/CLAUDE.md decision 3/4), so "confirm/dismiss anything at any time" is
    # not a supported operation; a request for a non-current id fails closed
    # with a reason rather than silently reordering the queue.
    def handle_confirm(entry_id) -> dict:
        current = review_queue.current_id()
        if current is None or entry_id != current:
            return {"ok": False, "reason": "not the current review candidate", "entry_id": entry_id}
        entry = hazard_map.confirm(entry_id)
        if entry is None:
            return {"ok": False, "reason": "unknown hazard id", "entry_id": entry_id}
        review_queue.advance()
        print(f"Confirmed hazard entry #{entry_id}.")
        return {"ok": True, "entry_id": entry_id, "action": "confirm"}

    def handle_dismiss(entry_id) -> dict:
        # MUST run on this (the main loop) thread, not the HTTP thread -
        # hazard_map.dismiss() crops `last_valid_frame` right now to compute
        # the dismissal fingerprint (see HazardMap.dismiss/fingerprint_bbox).
        # A stale or wrong frame here would silently break the "spot changed
        # since dismissal" re-raise rule (CLAUDE.md decision 4's "better safe
        # than sorry" ruling) - the exact bug Phase 5 spent two debugging
        # rounds fixing (see fingerprint_bbox's own docstring above). Every
        # call to this function, whether from the 'n' key or from
        # commands.drain() below, already runs here for that reason - this
        # is not a new constraint Phase 7 introduces, just the first time
        # something other than the keyboard could reach this function.
        current = review_queue.current_id()
        if current is None or entry_id != current:
            return {"ok": False, "reason": "not the current review candidate", "entry_id": entry_id}
        entry = hazard_map.dismiss(entry_id, last_valid_frame)
        if entry is None:
            return {"ok": False, "reason": "unknown hazard id", "entry_id": entry_id}
        review_queue.advance()
        print(f"Dismissed entry #{entry_id} (not a hazard).")
        return {"ok": True, "entry_id": entry_id, "action": "dismiss"}

    cv2.imshow(WINDOW_NAME, prepare_for_display(first_frame))
    cv2.waitKey(1)

    try:
        for frame in camera.frames():
            if frame is not None:
                last_valid_frame = frame
                now = time.monotonic()

                results = model.predict(frame, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)

                person_boxes: list[tuple[float, float, float, float]] = []
                hazard_detections: list[tuple[str, tuple]] = []
                boxes = results[0].boxes
                if boxes is not None:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        bbox = tuple(float(v) for v in box.xyxy[0])
                        if cls_id == person_class_id:
                            person_boxes.append(bbox)
                        elif cls_id in hazard_class_id_to_label:
                            hazard_detections.append((hazard_class_id_to_label[cls_id], bbox))

                # Moved up from its old spot just before score_frame (Shaked,
                # 2026-09-12, FOURTH pass on the same live bug): every
                # person-occlusion check below (upstream scan-candidate
                # suppression, absence-counting, fingerprint-reraise, and the
                # new-object-alert backstop) was using ONLY `person_boxes` -
                # THIS SINGLE FRAME's raw YOLO output. A child mid-stride,
                # partially occluded by furniture, or at an odd angle can
                # simply fail this frame's confidence threshold - `person_
                # boxes` is then EMPTY, and no overlap/padding tuning can
                # help, because there is nothing to compare against. Every
                # occlusion check downstream now reads `occlusion_person_
                # boxes` instead - PersonTracker.entries, pruned only by
                # PERSON_STALE_SECONDS (1.0s), so a person detected up to a
                # second ago still counts even if THIS exact frame missed
                # them. `live_persons` (this call's freshly-matched subset)
                # still feeds score_frame/proximity below, unchanged.
                live_persons = person_tracker.update(person_boxes, frame_diagonal)
                occlusion_person_boxes = tuple(e.bbox for e in person_tracker.entries)
                if person_tracker.entries:
                    last_person_seen_at = now
                room_is_quiet = not person_tracker.entries and (
                    last_person_seen_at is None or now - last_person_seen_at >= QUIET_SECONDS_REQUIRED
                )

                for label, bbox in hazard_detections:
                    entry, created = hazard_map.propose_named(
                        bbox, label, frame_diagonal, is_first_scan=not first_scan_done,
                        frame=frame, quiet_ref=quiet_ref,
                    )
                    if created:
                        enqueue_and_maybe_alert(entry, "named detection")

                if socket_model is not None and now - last_socket_scan_time >= args.socket_scan_interval:
                    socket_results = socket_model.predict(frame, conf=args.socket_conf, imgsz=args.socket_imgsz, device=device, verbose=False)
                    socket_boxes = socket_results[0].boxes
                    if socket_boxes is not None:
                        for box in socket_boxes:
                            bbox = tuple(float(v) for v in box.xyxy[0])
                            entry, created = hazard_map.propose_named(
                                bbox, SOCKET_HAZARD_LABEL, frame_diagonal, is_first_scan=not first_scan_done,
                                frame=frame, quiet_ref=quiet_ref,
                            )
                            if created:
                                enqueue_and_maybe_alert(entry, "wall socket")
                    last_socket_scan_time = now

                if scan_model is not None and now - last_room_scan_time >= args.scan_interval:
                    coverage = person_coverage_frac(person_boxes, width, height)
                    if coverage > SCAN_PERSON_COVERAGE_SKIP_FRAC:
                        # Deferred, not skipped for good: retried on the next
                        # regular cadence tick (this is Layer A, not
                        # latency-critical - waiting one more interval for a
                        # person to clear the shot is an acceptable, simpler
                        # tradeoff over busy-polling every frame).
                        last_room_scan_time = now
                    else:
                        raw_candidates = generate_scan_candidates(frame, scan_model, occlusion_person_boxes, args.scan_imgsz, device)
                        diff = hazard_map.apply_scan_candidates(
                            raw_candidates, frame, frame_diagonal, is_first_scan_cycle=(room_scan_index == 0),
                            person_boxes=occlusion_person_boxes, quiet_ref=quiet_ref,
                        )
                        for entry in diff.arrived:
                            enqueue_and_maybe_alert(entry, "room scan")
                        for entry in diff.reraised:
                            enqueue_and_maybe_alert(entry, "spot changed since dismissal")
                        for entry in diff.removed:
                            review_queue.discard(entry.id)
                        for entry in diff.restored:
                            # Back exactly as it was, silently - no alert.
                            if entry.state == HAZARD_STATE_PENDING and entry.id not in review_queue.ids():
                                review_queue.enqueue(entry.id)
                        # Refresh the quiet reference AFTER comparing against
                        # it: big changes are only absorbed inside spots the
                        # map knows, never under still-unconfirmed candidates
                        # (see QuietReference).
                        if room_is_quiet:
                            quiet_ref.update(
                                frame,
                                known_bboxes=[e.bbox for e in hazard_map.entries],
                                protected_bboxes=hazard_map.provisional_bboxes(),
                            )
                        room_scan_index += 1
                        if room_scan_index == 1:
                            first_scan_done = True
                        last_room_scan_time = now

                # Phase 6 (backend-agent): coarse-cadence auto-delete sweep
                # for undecided-pending clips older than
                # CLIP_PENDING_TIMEOUT_HOURS (backend/persistence.py) - same
                # "track a wall-clock interval against time.monotonic()"
                # idiom as --scan-interval/--socket-scan-interval above, not
                # a new pattern. Not latency-critical (Layer A-adjacent
                # housekeeping, not Layer B), so it runs inline rather than
                # on its own thread - sweep_expired_clips is a handful of
                # DB rows at most per call at this write volume.
                if args.persistence_enabled and now - last_sweep_time >= args.sweep_interval:
                    swept = sweep_expired_clips(db_path=args.db_path)
                    if swept:
                        print(f"Auto-delete sweep: expired {swept} undecided pending clip(s).")
                    last_sweep_time = now

                live_person_ids = {p.id for p in live_persons}
                for key in list(rolling_windows.keys()):
                    if key[0] not in live_person_ids:
                        del rolling_windows[key]

                alert_eligible_hazards = [e for e in hazard_map.entries if hazard_alerts_on_approach(e)]
                per_person, frame_risk = score_frame(live_persons, alert_eligible_hazards, frame_diagonal, rolling_windows)

                for signal in alert_manager.update_proximity(per_person, now):
                    handle_alert_signal(signal, now)

                annotated = frame.copy()

                review_candidate_id = review_queue.current_id()
                for hazard in hazard_map.entries:
                    draw_hazard_box(annotated, hazard, is_review_candidate=(hazard.id == review_candidate_id))
                for person in live_persons:
                    draw_person_box(annotated, person)

                # Phase 5 buffer/clip capture point: boxes only, no
                # diagnostics, no connector line yet - CLAUDE.md decision 1
                # (boxes are product, everything drawn below this point is
                # developer-only debug overlay that must never reach a
                # served frame). This is also exactly the "clean annotated
                # frame" Phase 7's /video_feed is meant to be built from,
                # one phase early, for free.
                encoded = rolling_buffer.append(annotated, now)

                # Phase 7: publish that EXACT clean-annotated JPEG - not a
                # second encode, not a second annotation path. `encoded` is
                # already the same cv2.imencode() result the rolling buffer
                # just stored for clip-saving (MJPEG is nothing but a stream
                # of JPEGs, so there is no reason to pay for a second
                # cv2.imencode call on the same pixels). Publishing it here,
                # above the "LOCAL cv2.imshow debug window only" section
                # below, makes CLAUDE.md decision 1 ("diagnostics never
                # reach the served frame") a structural fact rather than a
                # matter of discipline: a future diagnostic overlay added
                # below this line physically cannot leak into /video_feed
                # without ALSO corrupting saved clips, which would be caught
                # immediately (see rolling_buffer.append's own comment,
                # unchanged above, which already named this as the "clean
                # annotated frame Phase 7's /video_feed is meant to be built
                # from").
                #
                # `smoothed_fps` in this frame's published status is the
                # value carried over from the PREVIOUS frame (the FPS
                # smoothing update happens further below, inside the debug-
                # only section) - a harmless one-frame lag given it's already
                # an EMA over many frames, not a fresh instantaneous read
                # either way; see FPS_SMOOTHING_ALPHA / draw_overlay_line's
                # FPS line below for the value this mirrors.
                if args.serve and encoded is not None:
                    # Read the banner at THIS point in the frame, before the
                    # pacing window's poll() below can release a held alert -
                    # matching the pre-extraction ordering exactly, where
                    # /risk_status was built from alert_text as it stood here.
                    banner_text, banner_active = alert_dispatcher.banner(now)
                    # Same instant, same accessor family, so /risk_status's
                    # alert.clip can never point at a different alert than
                    # alert.text/active do.
                    banner_clip = alert_dispatcher.current_clip(now)
                    status = build_risk_status(
                        camera_index=camera.index,
                        camera_name=camera.resolved_name,
                        width=width,
                        height=height,
                        frame_risk=frame_risk,
                        live_persons=live_persons,
                        per_person=per_person,
                        hazard_map=hazard_map,
                        review_queue=review_queue,
                        alert_text=banner_text,
                        alert_active=banner_active,
                        alert_clip=banner_clip,
                        smoothed_fps=smoothed_fps,
                        model_name=args.model,
                        imgsz=args.imgsz,
                        conf=args.conf,
                        device=device,
                        scan_enabled=args.scan_enabled,
                        socket_detect_enabled=args.socket_detect_enabled,
                        persistence_enabled=args.persistence_enabled,
                    )
                    shared.publish(encoded.tobytes(), status)

                if encoded is not None:
                    clip_recorder.add_tail_frame(encoded, now)
                for path, clip_event in clip_recorder.poll(now):
                    print(f"Clip write started: {path}")
                    if args.persistence_enabled:
                        db_event_id = event_writer.db_id_for(clip_event.id)
                        if db_event_id is not None:
                            insert_pending_clip(db_event_id, path, clip_event.hazard_label, db_path=args.db_path)
                        else:
                            # Should not happen in practice: should_trigger_clip
                            # only fires for PROXIMITY events at peak_zone=='red',
                            # and RED signals bypass AlertArbiter's pacing
                            # entirely (see alert_priority/AlertArbiter.offer), so
                            # the triggering event is always voiced - and
                            # therefore persisted - on the very same frame the
                            # clip is triggered, before poll() ever returns this
                            # path. Guarded rather than crashing, since
                            # clips.event_id is NOT NULL.
                            print(
                                f"Warning: clip {path} triggered by event #{clip_event.id} which has no "
                                "persisted row - skipping clip DB insert."
                            )
                alert_dispatcher.poll(now)

                # --- everything below is the LOCAL cv2.imshow debug window
                # only (connector line + diagnostics) - exempt from decision
                # 1's pixels-vs-JSON split; see CLAUDE.md decision 1.
                for person in live_persons:
                    nearest = per_person.get(person.id)
                    if nearest is not None:
                        hazard, _smoothed, zone = nearest
                        draw_connector(annotated, person, hazard, zone)

                now = time.monotonic()
                instantaneous_fps = 1.0 / max(now - last_frame_time, 1e-6)
                last_frame_time = now
                smoothed_fps = (
                    instantaneous_fps if smoothed_fps is None
                    else FPS_SMOOTHING_ALPHA * instantaneous_fps + (1 - FPS_SMOOTHING_ALPHA) * smoothed_fps
                )

                draw_overlay_line(annotated, f"FPS: {smoothed_fps:.1f}", 1)
                draw_overlay_line(annotated, f"{args.model}  imgsz={args.imgsz}  conf={args.conf}  {device}", 2)
                draw_risk_readout(annotated, frame_risk, hazard_map, review_queue)
                draw_debug_ids(annotated, hazard_map)

                if review_candidate_id is not None:
                    candidate_entry = hazard_map.get(review_candidate_id)
                    if candidate_entry is not None:
                        cx1, cy1, cx2, cy2 = (int(round(v)) for v in candidate_entry.bbox)
                        # above_offset=24 clears the state label (drawn 8px
                        # above the same box top); below_offset=40 keeps the
                        # same clearance when both flip below near the top
                        # edge, so the two labels never land on each other.
                        review_label_y = label_anchor_y(cy1, height, above_offset=24, below_offset=40)
                        draw_label(
                            annotated, review_candidate_label(1, len(review_queue)),
                            (cx1, review_label_y), REVIEW_CANDIDATE_OUTLINE_COLOR,
                        )

                banner_text, banner_active = alert_dispatcher.banner(now)
                if banner_active:
                    draw_overlay_line(annotated, f"ALERT: {banner_text}", 5)

                cv2.imshow(WINDOW_NAME, prepare_for_display(annotated))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("h"):
                entry_id = review_queue.current_id()
                if entry_id is not None:
                    handle_confirm(entry_id)
            elif key == ord("n"):
                entry_id = review_queue.current_id()
                if entry_id is not None:
                    handle_dismiss(entry_id)

            # Phase 7: drain any confirm/dismiss commands a client sent
            # over HTTP since the last frame - dispatched to the EXACT same
            # handle_confirm/handle_dismiss functions the h/n
            # keys above just called, so the two entry points can never
            # decide the same id two different ways. This runs on the main
            # loop thread (same thread that owns hazard_map/review_queue) by
            # design - see this file's module-level "Why the camera loop
            # keeps the main thread" note and handle_dismiss's own docstring
            # for why dismiss in particular cannot safely run anywhere else.
            if args.serve:
                commands.drain({
                    "confirm": handle_confirm,
                    "dismiss": handle_dismiss,
                })

            if key == ord("q"):
                print("Quit key pressed - exiting.")
                break

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                print("Window closed - exiting.")
                break

    except KeyboardInterrupt:
        print("Interrupted (Ctrl+C) - exiting.")

    finally:
        camera.release()
        cv2.destroyAllWindows()
        # Phase 7: unblock any client(s) parked on a /video_feed streaming
        # response's `while True: yield next frame` loop - without this,
        # exiting risk_engine.py (this process) leaves a connected browser
        # tab or ui-agent client hanging indefinitely instead of seeing the
        # stream end.
        if shared is not None:
            shared.mark_stopped()


if __name__ == "__main__":
    main()
