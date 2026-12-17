import argparse
import csv
import math
import sys

from datetime import datetime
from itertools import islice
from pathlib import Path
from time import perf_counter

import cv2
import yaml

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from app.virtual_gate import GateCounter


# ==========================================
# TRACKER CONFIGURATIONS
# ==========================================

BASELINE_TRACKER = (
    ROOT / "tracker/botsort_baseline.yaml"
)

UPDATED_TRACKER = (
    ROOT / "tracker/custom_botsort.yaml"
)


# ==========================================
# GATE CONFIGURATION
# ==========================================

LINE_A = ((261, 257), (713, 427))
LINE_B = ((223, 262), (716, 454))

EMA = 0.3
CONFIDENCE = 0.1


# ==========================================
# VERIFY FAIR COMPARISON
# ==========================================

def verify_configs():

    with BASELINE_TRACKER.open() as f:
        baseline = yaml.safe_load(f)

    with UPDATED_TRACKER.open() as f:
        updated = yaml.safe_load(f)

    differences = {
        key: (baseline.get(key), updated.get(key))
        for key in baseline.keys() | updated.keys()
        if baseline.get(key) != updated.get(key)
    }

    print("\nTracker configuration differences:")

    for key, values in differences.items():
        print(f"{key}: {values[0]} -> {values[1]}")

    if differences != {
        "match_thresh": (0.8, 0.65)
    }:

        raise ValueError(
            "Only match_thresh should change "
            "from 0.8 to 0.65."
        )


# ==========================================
# VIDEO INFORMATION
# ==========================================

def video_info(video_path):

    cap = cv2.VideoCapture(str(video_path))

    try:

        if not cap.isOpened():
            raise RuntimeError("Cannot open video")

        fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        total = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

    finally:

        cap.release()

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid video FPS")

    return fps, width, height, total


# ==========================================
# RUN INDIVIDUAL TRACKER EXPERIMENT
# ==========================================

def run_experiment(
    name,
    video_path,
    model_path,
    tracker_path,
    seconds,
    out_dir
):

    fps, width, height, total = video_info(
        video_path
    )

    max_frames = math.ceil(seconds * fps)

    if total > 0:
        max_frames = min(max_frames, total)

    # Ensure the original calibration is applicable.

    if (width, height) != (848, 474):

        raise ValueError(
            "Expected the original 848x474 CCTV video. "
            "Gate coordinates must match its resolution."
        )

    experiment_dir = out_dir / name

    experiment_dir.mkdir(parents=True)

    output_video = (
        experiment_dir / "processed.mp4"
    )

    track_csv = (
        experiment_dir / "tracks.csv"
    )

    event_csv = (
        experiment_dir / "events.csv"
    )

    frame_csv = (
        experiment_dir / "frames.csv"
    )

    # ======================================
    # FRESH MODEL AND COUNTER
    # ======================================

    model = YOLO(str(model_path))

    counter = GateCounter(
        LINE_A,
        LINE_B,
        fps,
        tolerance_px=3,
        smoothing=EMA,
        max_bridge_seconds=1.0
    )

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():

        writer.release()

        raise RuntimeError(
            "Cannot create output video"
        )

    seen_ids = set()
    previous_ids = set()

    last_seen = {}

    tracked_observations = 0
    reappearance_count = 0
    disappearance_count = 0
    processed_frames = 0
    empty_frames = 0

    start = perf_counter()

    results = None

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {name}")
    print("=" * 65)

    print(f"Model: {model_path}")
    print(f"Tracker: {tracker_path}")
    print(f"Frames to process: {max_frames}")
    print(f"EMA: {EMA}")

    try:

        with (
            track_csv.open("w", newline="") as tf,
            event_csv.open("w", newline="") as ef,
            frame_csv.open("w", newline="") as ff
        ):

            track_writer = csv.writer(tf)
            event_writer = csv.writer(ef)
            frame_writer = csv.writer(ff)

            track_writer.writerow([
                "frame",
                "time_s",
                "track_id",
                "confidence",
                "x1", "y1", "x2", "y2",
                "raw_x", "raw_y",
                "smoothed_x", "smoothed_y",
                "gap_frames",
                "status"
            ])

            event_writer.writerow([
                "frame",
                "time_s",
                "track_id",
                "event"
            ])

            frame_writer.writerow([
                "frame",
                "time_s",
                "returned_boxes",
                "tracked_people",
                "new_ids",
                "disappeared_ids",
                "reappeared_ids",
                "visible_ids",
                "entries",
                "exits"
            ])

            # ==================================
            # START TRACKING
            # ==================================

            results = model.track(
                source=str(video_path),
                tracker=str(tracker_path),
                classes=[0],
                device=0,
                persist=True,
                stream=True,
                verbose=False,
                conf=CONFIDENCE
            )

            # Process only the requested duration.

            for n, result in enumerate(
                islice(results, max_frames)
            ):

                if n == 0:

                    print(
                        f"Inference device: "
                        f"{model.predictor.device}"
                    )

                frame = result.plot()

                video_time = round(n / fps, 4)

                current_ids = set()
                new_ids = set()
                reappeared_ids = set()

                returned_boxes = (
                    len(result.boxes)
                    if result.boxes is not None
                    else 0
                )

                # ==============================
                # DRAW GATE
                # ==============================

                cv2.line(
                    frame,
                    *LINE_A,
                    (0, 0, 255),
                    4
                )

                cv2.line(
                    frame,
                    *LINE_B,
                    (0, 255, 0),
                    4
                )

                # ==============================
                # PROCESS TRACKED PEOPLE
                # ==============================

                if (
                    result.boxes is not None
                    and result.boxes.id is not None
                ):

                    boxes = (
                        result.boxes.xyxy.cpu().numpy()
                    )

                    ids = (
                        result.boxes.id
                        .int().cpu().tolist()
                    )

                    confidences = (
                        result.boxes.conf.cpu().tolist()
                    )

                    for box, tid, confidence in zip(
                        boxes, ids, confidences
                    ):

                        x1, y1, x2, y2 = map(
                            float, box
                        )

                        point = (
                            (x1 + x2) / 2,
                            y2
                        )

                        current_ids.add(tid)

                        tracked_observations += 1

                        # Track continuity information

                        if tid not in seen_ids:

                            new_ids.add(tid)

                            status = "NEW"

                            gap = 0

                        else:

                            gap = n - last_seen[tid]

                            if gap > 1:

                                status = "REAPPEARED"

                                reappeared_ids.add(tid)

                            else:

                                status = "CONTINUOUS"

                        seen_ids.add(tid)

                        last_seen[tid] = n

                        # Update gate counter

                        events = counter.update(
                            tid, point, n
                        )

                        smoothed = (
                            counter.tracks[tid]["p"]
                        )

                        # Draw smoothed tracking point

                        cv2.circle(
                            frame,
                            tuple(
                                round(v)
                                for v in smoothed
                            ),
                            5,
                            (0, 255, 255),
                            -1
                        )

                        # Save tracking observation

                        track_writer.writerow([
                            n,
                            video_time,
                            tid,
                            round(confidence, 4),
                            round(x1, 2),
                            round(y1, 2),
                            round(x2, 2),
                            round(y2, 2),
                            round(point[0], 2),
                            round(point[1], 2),
                            round(smoothed[0], 2),
                            round(smoothed[1], 2),
                            gap,
                            status
                        ])

                        # Save crossing events

                        for event in events:

                            event_writer.writerow([
                                n,
                                video_time,
                                tid,
                                event
                            ])

                            print(
                                f"[{video_time:.2f}s] "
                                f"{event} | ID: {tid}"
                            )

                # ==============================
                # TRACK CONTINUITY STATISTICS
                # ==============================

                disappeared_ids = (
                    previous_ids - current_ids
                )

                disappearance_count += len(
                    disappeared_ids
                )

                reappearance_count += len(
                    reappeared_ids
                )

                if not current_ids:
                    empty_frames += 1

                counter.expire(n)

                def format_ids(values):

                    return ";".join(
                        map(str, sorted(values))
                    )

                frame_writer.writerow([
                    n,
                    video_time,
                    returned_boxes,
                    len(current_ids),
                    format_ids(new_ids),
                    format_ids(disappeared_ids),
                    format_ids(reappeared_ids),
                    format_ids(current_ids),
                    counter.entries,
                    counter.exits
                ])

                previous_ids = current_ids.copy()

                # ==============================
                # DISPLAY EXPERIMENT INFORMATION
                # ==============================

                cv2.putText(
                    frame,
                    name,
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Entries: {counter.entries}",
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Exits: {counter.exits}",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Time: {video_time:.2f}s",
                    (20, 135),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                writer.write(frame)

                processed_frames += 1

                # ==============================
                # TERMINAL PROGRESS
                # ==============================

                if (
                    processed_frames % 100 == 0
                    or processed_frames == max_frames
                ):

                    print(
                        f"Progress: "
                        f"{processed_frames}/{max_frames} "
                        f"| Distinct IDs: {len(seen_ids)}",
                        flush=True
                    )

    finally:

        if results is not None:
            results.close()

        writer.release()

    if processed_frames != max_frames:

        raise RuntimeError(
            f"Expected {max_frames} frames, "
            f"processed {processed_frames}"
        )

    elapsed = perf_counter() - start

    summary = {
        "experiment": name,
        "processed_frames": processed_frames,
        "entries": counter.entries,
        "exits": counter.exits,
        "distinct_ids": len(seen_ids),
        "tracked_observations": tracked_observations,
        "disappearances": disappearance_count,
        "reappearances": reappearance_count,
        "empty_frames": empty_frames,
        "processing_seconds": round(elapsed, 2),
        "processing_fps": round(
            processed_frames / max(elapsed, 0.001),
            2
        )
    }

    print(f"\nCompleted: {name}")

    for key, value in summary.items():

        if key != "experiment":
            print(f"{key}: {value}")

    return summary


# ==========================================
# MAIN COMPARISON
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Compare BoT-SORT configurations"
    )

    parser.add_argument(
        "--video",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=20
    )

    args = parser.parse_args()

    if not args.video.is_file():
        raise FileNotFoundError(args.video)

    if not args.model.is_file():
        raise FileNotFoundError(args.model)

    if (
        not math.isfinite(args.seconds)
        or args.seconds <= 0
    ):
        raise ValueError("Invalid duration")

    # Ensure only match_thresh differs.

    verify_configs()

    out_dir = (
        ROOT
        / "runs/tracker_comparison"
        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    out_dir.mkdir(parents=True)

    experiments = [

        (
            "baseline_0_8",
            BASELINE_TRACKER
        ),

        (
            "updated_0_65",
            UPDATED_TRACKER
        )
    ]

    summaries = []

    for name, tracker in experiments:

        summary = run_experiment(
            name,
            args.video,
            args.model,
            tracker,
            args.seconds,
            out_dir
        )

        summaries.append(summary)

    # ======================================
    # SAVE COMPARISON SUMMARY
    # ======================================

    with (out_dir / "summary.csv").open(
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summaries[0].keys())
        )

        writer.writeheader()

        writer.writerows(summaries)

    # ======================================
    # DISPLAY FINAL COMPARISON
    # ======================================

    print("\n" + "=" * 70)
    print("BOT-SORT COMPARISON RESULTS")
    print("=" * 70)

    print(
        f'{"Metric":<28}'
        f'{"Baseline 0.8":>20}'
        f'{"Updated 0.65":>20}'
    )

    for key in summaries[0]:

        if key == "experiment":
            continue

        print(
            f"{key:<28}"
            f"{summaries[0][key]:>20}"
            f"{summaries[1][key]:>20}"
        )

    print("\nResults saved to:")
    print(out_dir)

    print("=" * 70)


if __name__ == "__main__":

    main()