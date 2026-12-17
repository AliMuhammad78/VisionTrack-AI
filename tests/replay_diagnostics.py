"""
Offline experiments: point filters and
consecutive line confirmation.
"""

import argparse
import csv
import math
import sys

from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from app.virtual_gate import GateCounter, intersection_time


# ==========================================
# DIAGNOSTIC SESSION
# ==========================================

RUN_ID = "8ca89b80d4f94f69b930ccd696582a84"

DEFAULT_DIR = (
    ROOT / "runs/processing" / RUN_ID / "diagnostics"
)


# ==========================================
# CSV HELPER FUNCTIONS
# ==========================================

def read_rows(path):

    with path.open(
        newline="",
        encoding="utf-8-sig"
    ) as f:

        return list(csv.DictReader(f))


def write_rows(path, fields, rows):

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


# ==========================================
# EXPERIMENTAL MULTI-FRAME COUNTER
# ==========================================

class ConfirmationCounter(GateCounter):

    """
    Experimental counter requiring consecutive
    observations beyond a virtual line before
    confirming a crossing.
    """

    def __init__(
        self,
        *args,
        confirm_frames=1,
        **kwargs
    ):

        super().__init__(*args, **kwargs)

        self.confirm_frames = confirm_frames

    def update(self, tid, p, frame):

        # Preserve exact original counting behaviour
        # for baseline and filter-only experiments.

        if self.confirm_frames == 1:

            return super().update(tid, p, frame)

        state = self.tracks.get(tid)

        if state is None:

            return self.initialize(
                tid, p, frame, "new track"
            )

        gap = frame - state["seen"]

        if gap <= 0:

            return []

        # Reset after long observation gaps

        if gap > self.max_bridge:

            self.cancel(
                tid, frame, state,
                "observation gap too long"
            )

            return self.initialize(
                tid, p, frame,
                "reacquired; reset"
            )

        # Crossing timeout

        if (
            state["started"] is not None
            and frame - state["started"] > self.max_gap
        ):

            self.cancel(
                tid, frame, state,
                "crossing timeout"
            )

        # ======================================
        # EMA SMOOTHING
        # ======================================

        prev = state["p"]

        alpha = 1 - (1 - self.alpha) ** gap

        p = tuple(
            a + alpha * (float(b) - a)
            for a, b in zip(prev, p)
        )

        state["p"] = p

        transitions = []

        # ======================================
        # ANALYZE BOTH VIRTUAL LINES
        # ======================================

        for name, line in self.lines.items():

            ls = state["lines"][name]

            d0 = self.distance(name, prev)
            d1 = self.distance(name, p)

            # Consecutive observations are required.

            if gap > 1:

                ls["streak"] = 0

            # Detect actual line intersection.

            if (d0 >= 0) != (d1 >= 0):

                direction = (
                    "in" if d1 >= 0 else "out"
                )

                fraction = -d0 / (d1 - d0)

                t = intersection_time(
                    prev, p, *line
                )

                ls["candidate"] = (
                    state["seen"] + fraction * gap,
                    direction,
                    t is not None
                )

            new_side = self.side(d1)
            old_side = ls["stable"]

            # Still inside the tolerance band.

            if new_side is None:

                ls["streak"] = 0

                continue

            # ==================================
            # MULTI-FRAME CONFIRMATION
            # ==================================

            if (
                old_side is not None
                and old_side != new_side
            ):

                ls["streak"] = (
                    ls.get("streak", 0) + 1
                )

                if ls["streak"] < self.confirm_frames:

                    continue

                direction = (
                    "in" if new_side == 1 else "out"
                )

                candidate = ls["candidate"]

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

                transitions.append((
                    when,
                    name,
                    direction,
                    valid
                ))

            ls["stable"] = new_side
            ls["candidate"] = None
            ls["streak"] = 0

        state["seen"] = frame

        events = []

        # ======================================
        # ORIGINAL TWO-LINE SEQUENCE RULES
        # ======================================

        for _, name, direction, valid in sorted(
            transitions
        ):

            if not valid:

                self.cancel(
                    tid, frame, state,
                    "invalid crossing"
                )

                continue

            # Start entry sequence

            if (
                name == "A"
                and direction == "in"
                and state["armed"] == "OUTSIDE"
            ):

                state["pending"] = "ENTRY"
                state["started"] = frame
                state["armed"] = None

            # Start exit sequence

            elif (
                name == "B"
                and direction == "out"
                and state["armed"] == "INSIDE"
            ):

                state["pending"] = "EXIT"
                state["started"] = frame
                state["armed"] = None

            # Complete entry

            elif (
                name == "B"
                and direction == "in"
                and state["pending"] == "ENTRY"
            ):

                self.entries += 1

                events.append("ENTRY")

                state["pending"] = None
                state["started"] = None
                state["armed"] = None

            # Complete exit

            elif (
                name == "A"
                and direction == "out"
                and state["pending"] == "EXIT"
            ):

                self.exits += 1

                events.append("EXIT")

                state["pending"] = None
                state["started"] = None
                state["armed"] = None

            else:

                self.cancel(
                    tid, frame, state,
                    "incomplete or reversed sequence"
                )

        # Re-establish origin

        zone = self.zone(state)

        if zone in ("OUTSIDE", "INSIDE"):

            if state["pending"] is not None:

                self.cancel(
                    tid, frame, state,
                    "returned to end zone"
                )

            state["armed"] = zone

        elif state["pending"] is None:

            state["armed"] = None

        return events


# ==========================================
# BOUNDING-BOX JUMP DETECTION
# ==========================================

def suspicious_box(old, new):

    """
    Identify sudden changes in bounding-box
    height while the upper edge and horizontal
    centre remain relatively stationary.
    """

    x1, y1, x2, y2 = old

    a1, b1, a2, b2 = new

    h = max(1.0, y2 - y1)

    new_h = b2 - b1

    return (

        # Sudden bottom-edge movement

        abs(b2 - y2) >= max(8.0, 0.15 * h)

        # Significant height change

        and abs(new_h - h) >= 0.15 * h

        # Upper edge remains relatively stationary

        and abs(b1 - y1) <= max(3.0, 0.08 * h)

        # Horizontal centre remains stable

        and abs(
            (a1 + a2 - x1 - x2) / 2
        ) <= max(4.0, 0.10 * h)
    )


# ==========================================
# REPLAY TRACKING OBSERVATIONS
# ==========================================

def replay(
    observations,
    frames,
    line_a,
    line_b,
    fps,
    alpha,
    window=1,
    confirm=1,
    jump_filter=False
):

    counter = ConfirmationCounter(

        line_a,
        line_b,
        fps,

        tolerance_px=3,

        smoothing=alpha,

        max_bridge_seconds=1.0,

        confirm_frames=confirm
    )

    history = {}
    last_seen = {}
    accepted = {}
    holds = {}

    events = []
    jumps = []

    for frame in frames:

        for tid, x, y, box in observations.get(
            frame, []
        ):

            point = (x, y)

            # Reset filter history after gaps.

            if last_seen.get(tid) != frame - 1:

                history[tid] = deque(
                    maxlen=window
                )

                accepted.pop(tid, None)

                holds[tid] = 0

            last_seen[tid] = frame

            # ==================================
            # BOUNDING-BOX JUMP SUPPRESSION
            # ==================================

            if (

                jump_filter

                and tid in accepted

                and holds[tid] < 2

                and suspicious_box(
                    accepted[tid][0],
                    box
                )
            ):

                old_point = accepted[tid][1]

                jumps.append((
                    frame,
                    tid,
                    x,
                    y,
                    *old_point
                ))

                point = old_point

                holds[tid] += 1

            else:

                accepted[tid] = (
                    box,
                    point
                )

                holds[tid] = 0

            # ==================================
            # MEDIAN FILTERING
            # ==================================

            history[tid].append(point)

            point = tuple(

                median(
                    p[i] for p in history[tid]
                )

                for i in (0, 1)
            )

            # ==================================
            # UPDATE GATE COUNTER
            # ==================================

            for event in counter.update(
                tid,
                point,
                frame
            ):

                events.append((
                    frame,
                    tid,
                    event
                ))

        counter.expire(frame)

    return events, jumps


# ==========================================
# DETECT SUSPICIOUS RAPID REVERSALS
# ==========================================

def rapid_reversals(events, fps):

    previous = {}
    pairs = []

    for frame, tid, event in events:

        if tid in previous:

            old_frame, old_event = previous[tid]

            gap = (frame - old_frame) / fps

            if (
                old_event != event
                and gap <= 0.5
            ):

                pairs.append((

                    tid,

                    old_frame,

                    frame,

                    old_event,

                    event,

                    round(gap, 4)
                ))

        previous[tid] = (
            frame,
            event
        )

    return pairs


# ==========================================
# COMPARE INDIVIDUAL CROSSING EVENTS
# ==========================================

def event_changes(baseline, events, fps):

    """
    Compare same-ID and same-direction events
    within a 0.5-second matching window.

    This is a comparison with the baseline,
    not a ground-truth accuracy measurement.
    """

    unused = set(range(len(events)))

    rows = []

    for old_frame, tid, event in baseline:

        candidates = [

            i

            for i in unused

            if events[i][1:] == (tid, event)

            and abs(
                events[i][0] - old_frame
            ) <= 0.5 * fps
        ]

        if candidates:

            i = min(

                candidates,

                key=lambda i: (
                    abs(events[i][0] - old_frame),
                    i
                )
            )

            unused.remove(i)

            new_frame = events[i][0]

            rows.append((

                "MATCHED",

                tid,

                event,

                old_frame,

                new_frame,

                round(
                    (new_frame - old_frame) / fps,
                    4
                )
            ))

        else:

            rows.append((

                "REMOVED",

                tid,

                event,

                old_frame,

                "",

                ""
            ))

    for i in sorted(unused):

        frame, tid, event = events[i]

        rows.append((

            "ADDED",

            tid,

            event,

            "",

            frame,

            ""
        ))

    return rows


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(

        "--diagnostics",

        type=Path,

        default=DEFAULT_DIR
    )

    parser.add_argument(

        "--line-a",

        nargs=4,

        type=int,

        default=[261, 257, 713, 427]
    )

    parser.add_argument(

        "--line-b",

        nargs=4,

        type=int,

        default=[223, 262, 716, 454]
    )

    parser.add_argument(

        "--fps",

        type=float,

        default=None
    )

    args = parser.parse_args()

    line_a = (

        tuple(args.line_a[:2]),

        tuple(args.line_a[2:])
    )

    line_b = (

        tuple(args.line_b[:2]),

        tuple(args.line_b[2:])
    )

    # ======================================
    # LOAD ORIGINAL DIAGNOSTICS
    # ======================================

    tracks = read_rows(

        args.diagnostics
        / "track_diagnostics.csv"
    )

    frame_rows = read_rows(

        args.diagnostics
        / "frame_diagnostics.csv"
    )

    gate_rows = read_rows(

        args.diagnostics
        / "gate_diagnostics.csv"
    )

    frames = [

        int(r["frame"])

        for r in frame_rows
    ]

    if (
        not frames
        or frames != list(range(len(frames)))
    ):

        raise ValueError(
            "Frame log is empty or incomplete"
        )

    fps = (

        args.fps

        if args.fps is not None

        else (

            frames[-1]
            / float(frame_rows[-1]["video_time_s"])

            if frames[-1]

            else 30.0
        )
    )

    if not math.isfinite(fps) or fps <= 0:

        raise ValueError("Invalid FPS")

    # ======================================
    # GROUP OBSERVATIONS BY FRAME
    # ======================================

    observations = defaultdict(list)

    for r in tracks:

        frame = int(r["frame"])

        if not 0 <= frame < len(frames):

            raise ValueError(
                "Track frame outside frame log"
            )

        observations[frame].append((

            int(r["track_id"]),

            float(r["raw_x"]),

            float(r["raw_y"]),

            tuple(

                float(r[k])

                for k in (
                    "x1", "y1", "x2", "y2"
                )
            )
        ))

    recorded = [

        (
            int(r["frame"]),

            int(r["track_id"]),

            r["action"]
        )

        for r in gate_rows

        if r["action"] in ("ENTRY", "EXIT")
    ]

    # ======================================
    # VERIFY ORIGINAL BASELINE
    # ======================================

    baseline, _ = replay(

        observations,

        frames,

        line_a,

        line_b,

        fps,

        0.8
    )

    print("\n" + "=" * 80)

    print("VISIONTRACK ADVANCED OFFLINE REPLAY")

    print("=" * 80)

    print(f"Frames: {len(frames)}")

    print(f"Observations: {len(tracks)}")

    print(f"FPS: {fps:.5f}")

    print(f"Gate A: {line_a}")

    print(f"Gate B: {line_b}")

    print(

        f"Baseline exact event match: "

        f"{baseline == recorded}"
    )

    if baseline != recorded:

        raise RuntimeError(

            "Baseline mismatch. Check gate "
            "coordinates, FPS and counter version."
        )

    # ======================================
    # EXPERIMENT CONFIGURATIONS
    # ======================================

    # Format:
    # Name, EMA alpha, median window,
    # confirmation frames, jump filter

    experiments = [

        ("baseline", 0.8, 1, 1, False),

        ("ema_0_5", 0.5, 1, 1, False),

        ("ema_0_3", 0.3, 1, 1, False),

        ("median_3", 0.8, 3, 1, False),

        ("median_5", 0.8, 5, 1, False),

        ("confirm_2", 0.8, 1, 2, False),

        ("confirm_3", 0.8, 1, 3, False),

        ("ema05_confirm2", 0.5, 1, 2, False),

        ("ema03_confirm2", 0.3, 1, 2, False),

        ("ema03_confirm3", 0.3, 1, 3, False),

        ("jump_only", 0.8, 1, 1, True),

        ("jump_ema05_c2", 0.5, 1, 2, True),

        ("jump_ema03_c2", 0.3, 1, 2, True)
    ]

    # ======================================
    # OUTPUT DIRECTORY
    # ======================================

    out = (

        ROOT

        / "runs/replay"

        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    out.mkdir(parents=True)

    summary = []

    # ======================================
    # RUN EXPERIMENTS
    # ======================================

    print("\n" + "=" * 80)

    print("EXPERIMENT RESULTS")

    print("=" * 80)

    print(

        f'{"Experiment":<20}'

        f'{"Entries":>8}'

        f'{"Exits":>8}'

        f'{"Total":>8}'

        f'{"Pairs":>7}'

        f'{"Held":>7}'

        f'{"Removed":>9}'

        f'{"Added":>7}'
    )

    for (
        name,
        alpha,
        window,
        confirm,
        jump
    ) in experiments:

        events, jumps = replay(

            observations,

            frames,

            line_a,

            line_b,

            fps,

            alpha,

            window,

            confirm,

            jump
        )

        entries = sum(

            e == "ENTRY"

            for _, _, e in events
        )

        exits = sum(

            e == "EXIT"

            for _, _, e in events
        )

        pairs = rapid_reversals(
            events, fps
        )

        changes = event_changes(
            recorded, events, fps
        )

        removed = sum(

            r[0] == "REMOVED"

            for r in changes
        )

        added = sum(

            r[0] == "ADDED"

            for r in changes
        )

        print(

            f"{name:<20}"

            f"{entries:>8}"

            f"{exits:>8}"

            f"{len(events):>8}"

            f"{len(pairs):>7}"

            f"{len(jumps):>7}"

            f"{removed:>9}"

            f"{added:>7}"
        )

        summary.append((

            name,

            alpha,

            window,

            confirm,

            jump,

            entries,

            exits,

            len(events),

            len(pairs),

            len(jumps),

            removed,

            added
        ))

        # ==================================
        # SAVE CROSSING EVENTS
        # ==================================

        write_rows(

            out / f"{name}_events.csv",

            [
                "frame",
                "time_s",
                "track_id",
                "event"
            ],

            (

                (
                    f,
                    round(f / fps, 4),
                    tid,
                    e
                )

                for f, tid, e in events
            )
        )

        # ==================================
        # SAVE RAPID REVERSALS
        # ==================================

        write_rows(

            out / f"{name}_rapid_pairs.csv",

            [
                "track_id",
                "first_frame",
                "second_frame",
                "first_event",
                "second_event",
                "gap_s"
            ],

            pairs
        )

        # ==================================
        # SAVE EVENT DIFFERENCES
        # ==================================

        write_rows(

            out / f"{name}_changes.csv",

            [
                "status",
                "track_id",
                "event",
                "baseline_frame",
                "new_frame",
                "delay_s"
            ],

            changes
        )

        # ==================================
        # SAVE SUPPRESSED BOX JUMPS
        # ==================================

        write_rows(

            out / f"{name}_jumps.csv",

            [
                "frame",
                "track_id",
                "raw_x",
                "raw_y",
                "held_x",
                "held_y"
            ],

            jumps
        )

    # ======================================
    # SAVE SUMMARY
    # ======================================

    write_rows(

        out / "summary.csv",

        [
            "experiment",
            "ema_alpha",
            "median_window",
            "confirm_frames",
            "jump_filter",
            "entries",
            "exits",
            "total",
            "rapid_pairs",
            "held_observations",
            "removed_vs_baseline",
            "added_vs_baseline"
        ],

        summary
    )

    print("\n" + "=" * 80)

    print("REPLAY COMPLETED")

    print(f"Results saved: {out}")

    print("=" * 80)


if __name__ == "__main__":

    main()