"""
Direction-aware finite two-line gate with hysteresis,
per-camera calibration and detailed crossing diagnostics.
"""

import argparse
import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


# ==========================================
# GEOMETRY HELPER FUNCTIONS
# ==========================================

def intersection_time(p, q, a, b):
    """
    Fraction along p->q at its intersection
    with finite segment a->b.
    """

    dx, dy = q[0] - p[0], q[1] - p[1]
    ex, ey = b[0] - a[0], b[1] - a[1]

    den = dx * ey - dy * ex

    if abs(den) < 1e-9:
        return None

    t = (
        (a[0] - p[0]) * ey -
        (a[1] - p[1]) * ex
    ) / den

    u = (
        (a[0] - p[0]) * dy -
        (a[1] - p[1]) * dx
    ) / den

    if (
        -1e-9 <= t <= 1 + 1e-9
        and -1e-9 <= u <= 1 + 1e-9
    ):
        return min(1.0, max(0.0, t))

    return None


def cross(line, p):

    a, b = line

    return (
        (b[0] - a[0]) * (p[1] - a[1])
        -
        (b[1] - a[1]) * (p[0] - a[0])
    )


def midpoint(line):

    return tuple(
        (a + b) / 2
        for a, b in zip(*line)
    )


# ==========================================
# DIRECTIONAL GATE COUNTER
# ==========================================

class GateCounter:

    """
    Each ID must establish an origin,
    cross both finite lines in order,
    and leave the second line's tolerance band.

    Never merge unrelated tracking IDs.
    """

    def __init__(
        self,
        line_a,
        line_b,
        fps,
        max_gate_seconds=10,
        max_missing_seconds=1.5,
        tolerance_px=None,
        smoothing=0.8,
        max_bridge_seconds=0.3,
        logger=None
    ):

        # ======================================
        # VALIDATE CONFIGURATION
        # ======================================

        if not math.isfinite(fps) or fps <= 0:

            raise ValueError(
                "FPS must be positive"
            )

        if not 0 < smoothing <= 1:

            raise ValueError(
                "smoothing must be in (0, 1]"
            )

        if min(
            max_gate_seconds,
            max_missing_seconds,
            max_bridge_seconds
        ) <= 0:

            raise ValueError(
                "Time limits must be positive"
            )

        # ======================================
        # GATE GEOMETRY
        # ======================================

        self.lines = {
            "A": line_a,
            "B": line_b
        }

        self.lengths = {
            k: math.dist(*line)
            for k, line in self.lines.items()
        }

        if min(self.lengths.values()) < 1:

            raise ValueError(
                "Both gate lines must have nonzero length"
            )

        self.signs = {

            "A": (
                1
                if cross(
                    line_a,
                    midpoint(line_b)
                ) > 0
                else -1
            ),

            "B": (
                -1
                if cross(
                    line_b,
                    midpoint(line_a)
                ) > 0
                else 1
            )
        }

        # Lines must not overlap or intersect

        separation = min(

            *(
                self.distance("A", p)
                for p in line_b
            ),

            *(
                -self.distance("B", p)
                for p in line_a
            )
        )

        if separation <= 0:

            raise ValueError(
                "Gate lines overlap/cross: "
                "redraw A and B on opposite sides "
                "of the passage"
            )

        self.tolerance = (

            min(8.0, separation * 0.15)

            if tolerance_px is None

            else float(tolerance_px)
        )

        if not 0 < self.tolerance < separation / 2:

            raise ValueError(
                f"Tolerance must be > 0 and "
                f"< {separation / 2:.2f}px "
                f"for this gate"
            )

        # ======================================
        # COUNTING CONFIGURATION
        # ======================================

        self.fps = fps

        self.max_gap = max(
            1,
            round(fps * max_gate_seconds)
        )

        self.max_missing = max(
            1,
            round(fps * max_missing_seconds)
        )

        self.max_bridge = min(

            self.max_missing,

            max(
                1,
                round(fps * max_bridge_seconds)
            )
        )

        self.alpha = smoothing

        self.logger = logger

        self.tracks = {}

        self.entries = 0
        self.exits = 0

    # ==========================================
    # SIGNED DISTANCE FROM GATE LINE
    # ==========================================

    def distance(self, name, p):

        return (

            self.signs[name]

            * cross(self.lines[name], p)

            / self.lengths[name]
        )

    # ==========================================
    # DETERMINE SIDE OF LINE
    # ==========================================

    def side(self, d):

        if d >= self.tolerance:
            return 1

        if d <= -self.tolerance:
            return -1

        return None

    # ==========================================
    # DETERMINE TRACKING ZONE
    # ==========================================

    @staticmethod
    def zone(state):

        a, b = (

            state["lines"][k]["stable"]

            for k in ("A", "B")
        )

        if (a, b) == (-1, -1):
            return "OUTSIDE"

        if (a, b) == (1, 1):
            return "INSIDE"

        if (a, b) == (1, -1):
            return "TRANSITION"

        return "UNKNOWN"

    # ==========================================
    # DIAGNOSTIC STATE DESCRIPTION
    # ==========================================

    def describe_state(self, state):

        p = state["p"]

        distance_a = self.distance("A", p)

        distance_b = self.distance("B", p)

        stable_a = state["lines"]["A"]["stable"]

        stable_b = state["lines"]["B"]["stable"]

        return (

            f"zone={self.zone(state)}; "

            f"armed={state['armed']}; "

            f"pending={state['pending']}; "

            f"distance_A={distance_a:.2f}px; "

            f"distance_B={distance_b:.2f}px; "

            f"stable_A={stable_a}; "

            f"stable_B={stable_b}"
        )

    # ==========================================
    # DIAGNOSTIC LOGGER
    # ==========================================

    def log(
        self,
        tid,
        frame,
        action,
        state,
        line="",
        direction="",
        detail=""
    ):

        if self.logger is None:
            return

        x, y = state["p"]

        self.logger({

            "frame": frame,

            "video_time_s": round(
                frame / self.fps, 4
            ),

            "track_id": tid,

            "action": action,

            "line": line,

            "direction": direction,

            "x": round(x, 2),

            "y": round(y, 2),

            "zone": self.zone(state),

            "detail": detail,

            "entries": self.entries,

            "exits": self.exits
        })

    # ==========================================
    # INITIALIZE NEW TRACK
    # ==========================================

    def initialize(
        self,
        tid,
        p,
        frame,
        reason
    ):

        state = {

            "p": tuple(map(float, p)),

            "seen": frame,

            "lines": {},

            "armed": None,

            "pending": None,

            "started": None
        }

        for name in self.lines:

            state["lines"][name] = {

                "stable": self.side(
                    self.distance(name, p)
                ),

                "candidate": None
            }

        zone = self.zone(state)

        if zone in ("OUTSIDE", "INSIDE"):

            state["armed"] = zone

        self.tracks[tid] = state

        # Detailed initialization information

        self.log(

            tid,
            frame,
            "INIT",
            state,

            detail=(
                f"{reason}; "
                f"{self.describe_state(state)}"
            )
        )

        # Track starts between gate lines

        if zone == "TRANSITION":

            self.log(

                tid,
                frame,
                "INIT_TRANSITION",
                state,

                detail=(
                    "Track first observed between "
                    "the two gate lines. "
                    "No confirmed origin available."
                )
            )

        elif zone == "UNKNOWN":

            self.log(

                tid,
                frame,
                "INIT_UNKNOWN",
                state,

                detail=(
                    "Track initialized without a "
                    "confirmed gate zone. "
                    f"{self.describe_state(state)}"
                )
            )

        return []

    # ==========================================
    # CANCEL PENDING CROSSING
    # ==========================================

    def cancel(
        self,
        tid,
        frame,
        state,
        reason
    ):

        if state["pending"] is not None:

            started = state["started"]

            duration = (

                (frame - started) / self.fps

                if started is not None

                else 0
            )

            self.log(

                tid,
                frame,
                "CANCEL",
                state,

                direction=state["pending"],

                detail=(
                    f"{reason}; "
                    f"pending_duration={duration:.3f}s; "
                    f"{self.describe_state(state)}"
                )
            )

        # Original cancellation behaviour

        state["pending"] = None

        state["started"] = None

        state["armed"] = None

    # ==========================================
    # TRACK UPDATE AND CROSSING DETECTION
    # ==========================================

    def update(self, tid, p, frame):

        state = self.tracks.get(tid)

        # ======================================
        # NEW TRACK
        # ======================================

        if state is None:

            return self.initialize(

                tid,
                p,
                frame,

                "new track; no event on first observation"
            )

        # ======================================
        # OBSERVATION GAP
        # ======================================

        gap = frame - state["seen"]

        if gap <= 0:

            self.log(

                tid,
                frame,
                "INVALID_FRAME",
                state,

                detail=(
                    f"Non-increasing frame index; "
                    f"gap={gap}"
                )
            )

            return []

        if gap > 1:

            self.log(

                tid,
                frame,
                "OBSERVATION_GAP",
                state,

                detail=(

                    f"gap_frames={gap}; "

                    f"missing_frames={gap - 1}; "

                    f"gap_seconds={gap / self.fps:.3f}; "

                    f"maximum_bridge={self.max_bridge}; "

                    f"{self.describe_state(state)}"
                )
            )

        # Long observation gaps reset the state

        if gap > self.max_bridge:

            self.log(

                tid,
                frame,
                "RESET",
                state,

                detail=(
                    "Observation gap exceeded "
                    "maximum bridge duration; "
                    f"gap={gap} frames; "
                    f"{self.describe_state(state)}"
                )
            )

            self.cancel(

                tid,
                frame,
                state,

                "observation gap too long"
            )

            return self.initialize(

                tid,
                p,
                frame,

                f"reacquired after {gap} frames; reset"
            )

        # ======================================
        # CROSSING TIMEOUT
        # ======================================

        if (

            state["started"] is not None

            and frame - state["started"] > self.max_gap
        ):

            self.log(

                tid,
                frame,
                "TIMEOUT",
                state,

                direction=state["pending"] or "",

                detail=(
                    "Crossing exceeded maximum duration; "
                    f"elapsed_frames="
                    f"{frame - state['started']}; "
                    f"maximum_frames={self.max_gap}"
                )
            )

            self.cancel(

                tid,
                frame,
                state,

                "crossing timeout"
            )

        # ======================================
        # TRACKING POINT SMOOTHING
        # ======================================

        prev = state["p"]

        alpha = 1 - (1 - self.alpha) ** gap

        p = tuple(

            old + alpha * (float(new) - old)

            for old, new in zip(prev, p)
        )

        state["p"] = p

        transitions = []

        # Diagnostic reasons for rejected transitions

        rejection_reasons = {}

        # ======================================
        # ANALYZE BOTH GATE LINES
        # ======================================

        for name, line in self.lines.items():

            ls = state["lines"][name]

            d0 = self.distance(name, prev)

            d1 = self.distance(name, p)

            # ==================================
            # ACTUAL LINE INTERSECTION
            # ==================================

            if (d0 >= 0) != (d1 >= 0):

                direction = (

                    "in"
                    if d1 >= 0
                    else "out"
                )

                fraction = -d0 / (d1 - d0)

                t = intersection_time(

                    prev,
                    p,
                    *line
                )

                intersection_frame = (

                    state["seen"] + fraction * gap
                )

                ls["candidate"] = (

                    intersection_frame,

                    direction,

                    t is not None
                )

                # Log intersection before confirmation

                self.log(

                    tid,
                    frame,
                    "CANDIDATE",
                    state,

                    line=name,

                    direction=direction,

                    detail=(

                        f"intersection_frame="
                        f"{intersection_frame:.2f}; "

                        f"finite_intersection="
                        f"{t is not None}; "

                        f"previous_distance={d0:.2f}px; "

                        f"current_distance={d1:.2f}px; "

                        f"tolerance={self.tolerance:.2f}px"
                    )
                )

            # ==================================
            # HYSTERESIS / TOLERANCE BAND
            # ==================================

            new_side = self.side(d1)

            if new_side is None:

                # Log only when entering the band,
                # rather than logging every frame.

                if self.side(d0) is not None:

                    self.log(

                        tid,
                        frame,
                        "BAND_ENTER",
                        state,

                        line=name,

                        detail=(

                            "Tracking point entered "
                            "the tolerance band; "

                            f"distance={d1:.2f}px; "

                            f"tolerance="
                            f"{self.tolerance:.2f}px; "

                            f"candidate={ls['candidate']}"
                        )
                    )

                # Original behaviour:
                # wait for a confirmed side

                continue

            old_side = ls["stable"]

            candidate = ls["candidate"]

            # ==================================
            # CONFIRMED SIDE CHANGE
            # ==================================

            if (

                old_side is not None

                and old_side != new_side
            ):

                direction = (

                    "in"
                    if new_side == 1
                    else "out"
                )

                valid = (

                    candidate is not None

                    and candidate[1] == direction

                    and candidate[2]
                )

                when = (

                    candidate[0]

                    if candidate is not None

                    else float(frame)
                )

                if candidate is None:

                    rejection_reason = (
                        "No intersection candidate available"
                    )

                elif candidate[1] != direction:

                    rejection_reason = (
                        "Candidate direction does not "
                        "match confirmed direction"
                    )

                elif not candidate[2]:

                    rejection_reason = (
                        "Intersection occurred outside "
                        "finite line endpoints"
                    )

                else:

                    rejection_reason = ""

                rejection_reasons[name] = (
                    rejection_reason
                )

                transitions.append((

                    when,

                    name,

                    direction,

                    valid
                ))

            # ==================================
            # INITIAL SIDE ESTABLISHMENT
            # ==================================

            elif old_side is None:

                self.log(

                    tid,
                    frame,
                    "SIDE_ESTABLISHED",
                    state,

                    line=name,

                    detail=(

                        f"First confirmed side="
                        f"{new_side}; "

                        f"distance={d1:.2f}px; "

                        f"candidate={candidate}; "

                        "No previous stable side, "
                        "so no crossing event generated."
                    )
                )

            # ==================================
            # RETURN TO ORIGINAL SIDE
            # ==================================

            elif candidate is not None:

                self.log(

                    tid,
                    frame,
                    "BAND_RETURN",
                    state,

                    line=name,

                    direction=candidate[1],

                    detail=(

                        "Intersection candidate discarded "
                        "after returning to the original "
                        "stable side; "

                        f"side={old_side}; "

                        f"distance={d1:.2f}px"
                    )
                )

            # Preserve original state updates

            ls["stable"] = new_side

            ls["candidate"] = None

        state["seen"] = frame

        events = []

        # ======================================
        # PROCESS CONFIRMED CROSSINGS
        # ======================================

        for when, name, direction, valid in sorted(
            transitions
        ):

            detail = (

                f"intersection_frame={when:.2f}; "

                f"confirmed_frame={frame}; "

                f"{self.describe_state(state)}"
            )

            if not valid:

                detail += (

                    f"; rejection_reason="

                    f"{rejection_reasons.get(name, '')}"
                )

            self.log(

                tid,
                frame,

                "CROSS" if valid else "REJECT_CROSS",

                state,

                line=name,

                direction=direction,

                detail=detail
            )

            # ==================================
            # INVALID CROSSING
            # ==================================

            if not valid:

                self.cancel(

                    tid,
                    frame,
                    state,

                    rejection_reasons.get(name)

                    or "invalid line crossing"
                )

                continue

            # ==================================
            # START ENTRY SEQUENCE
            # ==================================

            if (

                name == "A"

                and direction == "in"

                and state["armed"] == "OUTSIDE"
            ):

                state["pending"] = "ENTRY"

                state["started"] = frame

                state["armed"] = None

                self.log(

                    tid,
                    frame,
                    "START",
                    state,

                    line=name,

                    direction=direction,

                    detail=(
                        "ENTRY started after crossing A. "
                        "Waiting for confirmed crossing B."
                    )
                )

            # ==================================
            # START EXIT SEQUENCE
            # ==================================

            elif (

                name == "B"

                and direction == "out"

                and state["armed"] == "INSIDE"
            ):

                state["pending"] = "EXIT"

                state["started"] = frame

                state["armed"] = None

                self.log(

                    tid,
                    frame,
                    "START",
                    state,

                    line=name,

                    direction=direction,

                    detail=(
                        "EXIT started after crossing B. "
                        "Waiting for confirmed crossing A."
                    )
                )

            # ==================================
            # COMPLETE ENTRY
            # ==================================

            elif (

                name == "B"

                and direction == "in"

                and state["pending"] == "ENTRY"
            ):

                self.entries += 1

                events.append("ENTRY")

                self.log(

                    tid,
                    frame,
                    "ENTRY",
                    state,

                    line=name,

                    direction=direction,

                    detail=(
                        "Successful A -> B crossing"
                    )
                )

                state["pending"] = None

                state["started"] = None

                state["armed"] = None

            # ==================================
            # COMPLETE EXIT
            # ==================================

            elif (

                name == "A"

                and direction == "out"

                and state["pending"] == "EXIT"
            ):

                self.exits += 1

                events.append("EXIT")

                self.log(

                    tid,
                    frame,
                    "EXIT",
                    state,

                    line=name,

                    direction=direction,

                    detail=(
                        "Successful B -> A crossing"
                    )
                )

                state["pending"] = None

                state["started"] = None

                state["armed"] = None

            # ==================================
            # UNMATCHED VALID LINE CROSSING
            # ==================================

            else:

                # NEW:
                # Previously this situation could
                # occur without a useful log entry.

                self.log(

                    tid,
                    frame,
                    "UNMATCHED_CROSS",
                    state,

                    line=name,

                    direction=direction,

                    detail=(

                        "Valid line crossing did not "
                        "match a valid entry/exit sequence; "

                        f"{self.describe_state(state)}"
                    )
                )

                self.cancel(

                    tid,
                    frame,
                    state,

                    "reversal or incomplete/out-of-order crossing"
                )

        # ======================================
        # UPDATE ORIGIN / ARMING STATE
        # ======================================

        zone = self.zone(state)

        if zone in ("OUTSIDE", "INSIDE"):

            # Preserve original sequence handling

            if state["pending"] is not None:

                self.cancel(

                    tid,
                    frame,
                    state,

                    "returned to an end zone "
                    "without valid sequence"
                )

            previous_armed = state["armed"]

            state["armed"] = zone

            if previous_armed != zone:

                self.log(

                    tid,
                    frame,
                    "REARM",
                    state,

                    detail=(

                        f"Origin established: {zone}; "

                        f"previous_origin="
                        f"{previous_armed}"
                    )
                )

        elif state["pending"] is None:

            if state["armed"] is not None:

                self.log(

                    tid,
                    frame,
                    "DISARM",
                    state,

                    detail=(
                        "Track left its confirmed origin "
                        "without an active crossing sequence"
                    )
                )

            state["armed"] = None

        return events

    # ==========================================
    # EXPIRE LOST TRACKS
    # ==========================================

    def expire(self, frame):

        for tid, state in list(
            self.tracks.items()
        ):

            missing_frames = (

                frame - state["seen"]
            )

            if missing_frames > self.max_missing:

                # Capture state before cancellation

                pending = state["pending"]

                candidate_a = (

                    state["lines"]["A"]["candidate"]
                )

                candidate_b = (

                    state["lines"]["B"]["candidate"]
                )

                # ==================================
                # LOST DURING CROSSING
                # ==================================

                if pending is not None:

                    self.log(

                        tid,
                        frame,
                        "LOST_PENDING",
                        state,

                        direction=pending,

                        detail=(

                            "Track disappeared before "
                            "crossing sequence completed; "

                            f"missing_frames="
                            f"{missing_frames}; "

                            f"missing_seconds="
                            f"{missing_frames / self.fps:.3f}; "

                            f"last_seen_frame="
                            f"{state['seen']}; "

                            f"candidate_A={candidate_a}; "

                            f"candidate_B={candidate_b}; "

                            f"{self.describe_state(state)}"
                        )
                    )

                # ==================================
                # LOST WITH UNCONFIRMED INTERSECTION
                # ==================================

                if (

                    candidate_a is not None

                    or candidate_b is not None
                ):

                    self.log(

                        tid,
                        frame,
                        "LOST_CANDIDATE",
                        state,

                        direction=pending or "",

                        detail=(

                            "Track lost with unconfirmed "
                            "line intersection; "

                            f"candidate_A={candidate_a}; "

                            f"candidate_B={candidate_b}; "

                            f"last_seen_frame="
                            f"{state['seen']}; "

                            f"{self.describe_state(state)}"
                        )
                    )

                # Original expiration behaviour

                self.cancel(

                    tid,
                    frame,
                    state,

                    "track expired"
                )

                self.log(

                    tid,
                    frame,
                    "EXPIRE",
                    state,

                    detail=(

                        "track lost; "

                        f"missing_frames="
                        f"{missing_frames}; "

                        f"last_seen_frame="
                        f"{state['seen']}; "

                        f"previous_pending={pending}"
                    )
                )

                del self.tracks[tid]


# ==========================================
# UNIQUE OUTPUT FILE
# ==========================================

def unique_output(out_dir, stem):

    """
    Preserve prior experiment results,
    including their diagnostic logs.
    """

    base = stem

    suffix = 1

    while any(

        (out_dir / f"{stem}{ext}").exists()

        for ext in (".mp4", "_events.csv")
    ):

        suffix += 1

        stem = f"{base}_{suffix}"

    return (

        out_dir / f"{stem}.mp4",

        out_dir / f"{stem}_events.csv"
    )


# ==========================================
# COMMAND-LINE INTERFACE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(

        "--video",

        default=str(
            ROOT
            / "data/videos/detection-count-ids/"
              "ancient-people-video.mp4"
        )
    )

    parser.add_argument(

        "--camera",

        default=None,

        help=(
            "Reuse only for the same fixed "
            "camera and framing"
        )
    )

    parser.add_argument(

        "--recalibrate",

        action="store_true"
    )

    parser.add_argument(

        "--manual",

        action="store_true",

        help=(
            "Skip automatic suggestion "
            "if calibration is needed"
        )
    )

    parser.add_argument(

        "--preview-seconds",

        type=float,

        default=30
    )

    parser.add_argument(

        "--device",

        default="0"
    )

    parser.add_argument(

        "--weights",

        default=str(
            ROOT / "models/weights/yolo26n.pt"
        )
    )

    parser.add_argument(

        "--tracker",

        default=str(
            ROOT / "tracker/custom_botsort.yaml"
        )
    )

    parser.add_argument(

        "--conf",

        type=float,

        default=0.1
    )

    parser.add_argument(

        "--tolerance-px",

        type=float,

        default=None,

        help="Override adaptive gate margin"
    )

    parser.add_argument(

        "--smoothing",

        type=float,

        default=0.8,

        help=(
            "Weight of latest point; "
            "1 disables smoothing"
        )
    )

    parser.add_argument(

        "--max-gate-seconds",

        type=float,

        default=10
    )

    parser.add_argument(

        "--max-missing-seconds",

        type=float,

        default=1.5
    )

    parser.add_argument(

        "--max-bridge-seconds",

        type=float,

        default=0.3
    )

    args = parser.parse_args()

    if not 0 < args.conf <= 1:

        parser.error(
            "--conf must be in (0, 1]"
        )

    import cv2

    from ultralytics import YOLO

    if __package__:

        from .calibrate_gate import (
            read_frame,
            load_gate,
            calibrate
        )

        from .auto_gate import suggest_gate

    else:

        from calibrate_gate import (
            read_frame,
            load_gate,
            calibrate
        )

        from auto_gate import suggest_gate

    # ======================================
    # INPUT CONFIGURATION
    # ======================================

    video = Path(args.video)

    camera = args.camera or video.stem

    device = (

        int(args.device)

        if args.device.isdigit()

        else args.device
    )

    model_path = Path(args.weights)

    tracker_path = Path(args.tracker)

    for path in (

        video,

        model_path,

        tracker_path
    ):

        if not path.is_file():

            raise FileNotFoundError(path)

    first = read_frame(video)

    h, w = first.shape[:2]

    cap = cv2.VideoCapture(str(video))

    fps = cap.get(cv2.CAP_PROP_FPS)

    cap.release()

    if not math.isfinite(fps) or fps <= 0:

        fps = 30.0

    # ======================================
    # GATE CALIBRATION
    # ======================================

    lines = (

        None

        if args.recalibrate

        else load_gate(camera, w, h)
    )

    if lines is None:

        suggestion = None

        if not args.manual:

            print(
                "Analyzing trajectories for an "
                "experimental gate suggestion..."
            )

            suggestion = suggest_gate(

                video,

                model_path,

                tracker_path,

                args.preview_seconds,

                device
            )

            if suggestion is None:

                print(
                    "Insufficient gate evidence: "
                    "draw the gate manually."
                )

        lines = calibrate(

            first,

            camera,

            suggestion
        )

        if lines is None:

            print("Calibration cancelled.")

            return

    else:

        print(
            f"Reusing saved gate for {camera}"
        )

    line_a, line_b = [

        tuple(
            tuple(map(int, p))
            for p in line
        )

        for line in lines
    ]

    # ======================================
    # INITIALIZE COUNTER
    # ======================================

    counter = GateCounter(

        line_a,

        line_b,

        fps,

        max_gate_seconds=args.max_gate_seconds,

        max_missing_seconds=args.max_missing_seconds,

        tolerance_px=args.tolerance_px,

        smoothing=args.smoothing,

        max_bridge_seconds=args.max_bridge_seconds
    )

    print(

        f"Gate tolerance: "
        f"{counter.tolerance:.2f}px | "

        f"Smoothing: "
        f"{counter.alpha:.2f}"
    )

    # ======================================
    # OUTPUT CONFIGURATION
    # ======================================

    out_dir = ROOT / "runs/virtual_gate"

    out_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    out_path, log_path = unique_output(

        out_dir,

        f"{video.stem}_gate"
    )

    fields = [

        "frame",

        "video_time_s",

        "track_id",

        "action",

        "line",

        "direction",

        "x",

        "y",

        "zone",

        "detail",

        "entries",

        "exits"
    ]

    seen_ids = set()

    model = YOLO(str(model_path))

    writer = cv2.VideoWriter(

        str(out_path),

        cv2.VideoWriter_fourcc(*"mp4v"),

        fps,

        (w, h)
    )

    if not writer.isOpened():

        writer.release()

        raise RuntimeError(
            "Cannot open output video writer"
        )

    # ======================================
    # PROCESS VIDEO
    # ======================================

    try:

        with log_path.open(

            "w",

            newline="",

            encoding="utf-8"

        ) as logfile:

            csv_writer = csv.DictWriter(

                logfile,

                fieldnames=fields
            )

            csv_writer.writeheader()

            counter.logger = csv_writer.writerow

            results = model.track(

                source=str(video),

                tracker=str(tracker_path),

                classes=[0],

                device=device,

                persist=True,

                stream=True,

                verbose=False,

                conf=args.conf
            )

            for n, result in enumerate(results):

                frame = result.plot()

                cv2.line(

                    frame,

                    *line_a,

                    (0, 0, 255),

                    4
                )

                cv2.line(

                    frame,

                    *line_b,

                    (0, 255, 0),

                    4
                )

                # Draw gate labels

                for line, label, color in [

                    (
                        line_a,
                        "A - OUTER",
                        (0, 0, 255)
                    ),

                    (
                        line_b,
                        "B - INNER",
                        (0, 255, 0)
                    )
                ]:

                    x, y = line[0]

                    cv2.putText(

                        frame,

                        label,

                        (
                            max(0, min(w - 180, x)),

                            max(24, y - 8)
                        ),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.7,

                        color,

                        2
                    )

                # Track pedestrians

                if (

                    result.boxes is not None

                    and result.boxes.id is not None
                ):

                    boxes = (

                        result.boxes.xyxy.cpu().numpy()
                    )

                    ids = (

                        result.boxes.id.int().cpu().tolist()
                    )

                    for box, tid in zip(
                        boxes, ids
                    ):

                        x1, y1, x2, y2 = box

                        p = (

                            (x1 + x2) / 2,

                            y2
                        )

                        seen_ids.add(tid)

                        events = counter.update(

                            tid,

                            p,

                            n
                        )

                        point = tuple(

                            round(v)

                            for v in counter.tracks[tid]["p"]
                        )

                        cv2.circle(

                            frame,

                            point,

                            5,

                            (0, 255, 255),

                            -1
                        )

                        for event in events:

                            print(

                                f"{event} | "

                                f"ID {tid} | "

                                f"Video time "
                                f"{n / fps:.2f}s | "

                                f"Entries "
                                f"{counter.entries} | "

                                f"Exits "
                                f"{counter.exits}"
                            )

                counter.expire(n)

                cv2.putText(

                    frame,

                    f"Entries: {counter.entries}",

                    (30, 50),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    1,

                    (0, 255, 0),

                    2
                )

                cv2.putText(

                    frame,

                    f"Exits: {counter.exits}",

                    (30, 95),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    1,

                    (0, 0, 255),

                    2
                )

                writer.write(frame)

    finally:

        counter.logger = None

        writer.release()

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print(

        f"Entries: {counter.entries} | "

        f"Exits: {counter.exits}"
    )

    print(

        f"Distinct observed track IDs: "

        f"{len(seen_ids)} "

        "(not a unique-person count)"
    )

    print(

        f"Saved: {out_path}\n"

        f"Crossing log: {log_path}"
    )


if __name__ == "__main__":

    main()