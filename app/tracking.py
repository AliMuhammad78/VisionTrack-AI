from pathlib import Path
from time import perf_counter
import csv
import math

import cv2
from ultralytics import YOLO

from app.virtual_gate import GateCounter
from app.calibrate_gate import read_frame


# ==========================================
# VISUALIZATION CONFIGURATION
# OpenCV uses BGR colour format
# ==========================================

COLOR_TRACKING = (255, 140, 40)
COLOR_PENDING = (0, 220, 255)
COLOR_ENTRY = (60, 210, 70)
COLOR_EXIT = (60, 60, 245)

BOX_OPACITY = 0.12
EVENT_DISPLAY_SECONDS = 2.0

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ==========================================
# CLIP BOUNDING BOX TO FRAME
# ==========================================

def clip_box(frame, box):

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = [
        round(float(v)) for v in box
    ]

    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))

    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


# ==========================================
# TRANSPARENT BOUNDING BOX FILL
# ==========================================

def fill_tracking_box(frame, bounds, color):

    x1, y1, x2, y2 = bounds

    roi = frame[y1:y2 + 1, x1:x2 + 1]

    if roi.size == 0:
        return

    overlay = roi.copy()
    overlay[:] = color

    cv2.addWeighted(
        overlay,
        BOX_OPACITY,
        roi,
        1 - BOX_OPACITY,
        0,
        dst=roi
    )


# ==========================================
# BOUNDING BOX AND EXISTING LABEL
# ==========================================

def draw_tracking_box(frame, bounds, color, label):

    x1, y1, x2, y2 = bounds

    h, w = frame.shape[:2]

    thickness = max(1, round(w / 500))

    font_scale = max(
        0.35,
        min(0.75, w / 1400)
    )

    # Draw bounding box border

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        thickness
    )

    # Calculate label dimensions

    (text_w, text_h), baseline = cv2.getTextSize(
        label,
        FONT,
        font_scale,
        1
    )

    label_height = text_h + baseline + 8

    label_x = max(
        0,
        min(x1, w - text_w - 8)
    )

    # Place label above box when possible

    if y1 >= label_height:

        label_top = y1 - label_height
        label_bottom = y1

    else:

        label_top = y1
        label_bottom = min(
            h - 1,
            y1 + label_height
        )

    label_right = min(
        w - 1,
        label_x + text_w + 8
    )

    # Draw coloured label background

    cv2.rectangle(
        frame,
        (label_x, label_top),
        (label_right, label_bottom),
        color,
        -1
    )

    # Use darker text on brighter backgrounds

    text_color = (
        (20, 20, 20)
        if color in (COLOR_PENDING, COLOR_ENTRY)
        else (255, 255, 255)
    )

    cv2.putText(
        frame,
        label,
        (
            label_x + 4,
            min(
                h - 1,
                label_top + text_h + 3
            )
        ),
        FONT,
        font_scale,
        text_color,
        1,
        cv2.LINE_AA
    )


# ==========================================
# PROFESSIONAL INFORMATION PANEL
# ==========================================

def draw_information_panel(
    frame,
    active_tracks,
    entries,
    exits
):

    h, w = frame.shape[:2]

    scale = max(
        0.4,
        min(
            1.3,
            w / 848,
            h / 474
        )
    )

    margin = max(4, round(10 * scale))

    panel_w = round(215 * scale)
    panel_h = round(130 * scale)

    x = margin
    y = margin

    right = min(w, x + panel_w)
    bottom = min(h, y + panel_h)

    roi = frame[y:bottom, x:right]

    if roi.size == 0:
        return

    # Semi-transparent dark panel

    overlay = roi.copy()
    overlay[:] = (24, 18, 12)

    cv2.addWeighted(
        overlay,
        0.78,
        roi,
        0.22,
        0,
        dst=roi
    )

    # Panel border

    cv2.rectangle(
        frame,
        (x, y),
        (right - 1, bottom - 1),
        (95, 75, 55),
        1
    )

    text_x = x + round(12 * scale)

    # Project title

    cv2.putText(
        frame,
        "VisionTrack",
        (text_x, y + round(28 * scale)),
        FONT,
        0.78 * scale,
        (255, 200, 80),
        max(1, round(2 * scale)),
        cv2.LINE_AA
    )

    # Separator

    cv2.line(
        frame,
        (
            text_x,
            y + round(39 * scale)
        ),
        (
            right - round(10 * scale),
            y + round(39 * scale)
        ),
        (100, 90, 80),
        1
    )

    # Information rows

    rows = [

        (
            f"Active Tracks: {active_tracks}",
            61,
            (240, 240, 240)
        ),

        (
            f"Entries: {entries}",
            86,
            COLOR_ENTRY
        ),

        (
            f"Exits: {exits}",
            111,
            COLOR_EXIT
        )
    ]

    for text, offset, color in rows:

        cv2.putText(
            frame,
            text,
            (
                text_x,
                y + round(offset * scale)
            ),
            FONT,
            0.58 * scale,
            color,
            max(1, round(1.5 * scale)),
            cv2.LINE_AA
        )


# ==========================================
# MAIN VIDEO PROCESSING FUNCTION
# ==========================================

def process_video(
    video_path,
    model_path,
    tracker_path,
    lines,
    output_path
):

    video_path = Path(video_path)
    output_path = Path(output_path)

    # ==========================================
    # VIDEO INFORMATION
    # ==========================================

    first = read_frame(video_path)

    h, w = first.shape[:2]

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_count = cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )

    cap.release()

    if not 0 < fps < float("inf"):
        fps = 30.0

    total_frames = (
        int(frame_count)
        if math.isfinite(frame_count)
        and frame_count > 0
        else 0
    )

    line_a, line_b = [
        tuple(tuple(map(int, p)) for p in line)
        for line in lines
    ]

    # ==========================================
    # GATE COUNTER
    # ORIGINAL SETTINGS PRESERVED
    # ==========================================

    counter = GateCounter(
        line_a,
        line_b,
        fps,
        tolerance_px=3,
        smoothing=0.8,
        max_bridge_seconds=1.0
    )

    model = YOLO(str(model_path))

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==========================================
    # OUTPUT DIRECTORIES
    # ==========================================

    snapshot_dir = (
        output_path.parent / "snapshots"
    )

    snapshot_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    diagnostics_dir = (
        output_path.parent / "diagnostics"
    )

    diagnostics_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    gate_log_path = (
        diagnostics_dir / "gate_diagnostics.csv"
    )

    track_log_path = (
        diagnostics_dir / "track_diagnostics.csv"
    )

    frame_log_path = (
        diagnostics_dir / "frame_diagnostics.csv"
    )

    # ==========================================
    # DIAGNOSTIC CSV COLUMNS
    # ==========================================

    gate_fields = [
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

    track_fields = [
        "frame",
        "video_time_s",
        "track_id",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "raw_x",
        "raw_y",
        "smoothed_x",
        "smoothed_y",
        "raw_distance_a",
        "raw_distance_b",
        "distance_a",
        "distance_b",
        "stable_side_a",
        "stable_side_b",
        "zone_before",
        "zone_after",
        "armed_before",
        "armed_after",
        "pending_before",
        "pending_after",
        "gap_frames",
        "gap_seconds",
        "tracking_status",
        "events",
        "entries",
        "exits"
    ]

    frame_fields = [
        "frame",
        "video_time_s",
        "returned_boxes",
        "tracked_people",
        "boxes_without_id",
        "visible_ids",
        "new_ids",
        "disappeared_ids",
        "reappeared_ids",
        "frame_events",
        "active_counter_tracks",
        "pending_crossings",
        "entries",
        "exits"
    ]

    # ==========================================
    # VIDEO WRITER
    # ==========================================

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h)
    )

    if not writer.isOpened():

        writer.release()

        raise RuntimeError(
            "Cannot create output video"
        )

    # ==========================================
    # TRACKING STATE
    # ==========================================

    seen_ids = set()
    previous_ids = set()

    last_seen = {}

    event_rows = []

    processed_frames = 0

    start_time = perf_counter()

    # Visualization-only event history

    recent_events = {}

    event_display_frames = max(
        1,
        round(EVENT_DISPLAY_SECONDS * fps)
    )

    def format_ids(ids):

        return ";".join(
            str(tid)
            for tid in sorted(ids)
        )

    # ==========================================
    # PROCESSING INFORMATION
    # ==========================================

    print("\n" + "=" * 60, flush=True)
    print("VISIONTRACK PROCESSING STARTED", flush=True)
    print("=" * 60, flush=True)

    print(f"Video: {video_path.name}", flush=True)
    print(f"Model: {model_path}", flush=True)
    print(f"Tracker: {tracker_path}", flush=True)
    print(f"Resolution: {w} x {h}", flush=True)
    print(f"Video FPS: {fps:.2f}", flush=True)

    print(
        f"Total frames: {total_frames or 'Unknown'}",
        flush=True
    )

    if total_frames:

        print(
            f"Video duration: {total_frames / fps:.2f}s",
            flush=True
        )

    print(f"Line A: {line_a}", flush=True)
    print(f"Line B: {line_b}", flush=True)

    print(
        f"Gate tolerance: {counter.tolerance}px",
        flush=True
    )

    print(
        f"EMA smoothing: {counter.alpha}",
        flush=True
    )

    print(
        f"Diagnostics: {diagnostics_dir}",
        flush=True
    )

    print("=" * 60, flush=True)

    # ==========================================
    # START TRACKING AND DIAGNOSTICS
    # ==========================================

    try:

        with (
            gate_log_path.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as gate_file,

            track_log_path.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as track_file,

            frame_log_path.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as frame_file
        ):

            gate_logger = csv.DictWriter(
                gate_file,
                fieldnames=gate_fields
            )

            track_logger = csv.DictWriter(
                track_file,
                fieldnames=track_fields
            )

            frame_logger = csv.DictWriter(
                frame_file,
                fieldnames=frame_fields
            )

            gate_logger.writeheader()
            track_logger.writeheader()
            frame_logger.writeheader()

            counter.logger = gate_logger.writerow

            # ==================================
            # YOLO + BOT-SORT
            # ORIGINAL SETTINGS PRESERVED
            # ==================================

            results = model.track(
                source=str(video_path),
                tracker=str(tracker_path),
                classes=[0],
                device=0,
                persist=True,
                stream=True,
                verbose=False,
                conf=0.1
            )

            # ==================================
            # FRAME PROCESSING LOOP
            # ==================================

            for n, result in enumerate(results):

                if n == 0:

                    predictor = getattr(
                        model,
                        "predictor",
                        None
                    )

                    actual_device = getattr(
                        predictor,
                        "device",
                        "Unknown"
                    )

                    print(
                        f"Inference device: {actual_device}",
                        flush=True
                    )

                # Use original frame because custom
                # coloured boxes will be drawn manually.

                frame = result.orig_img.copy()

                frame_events = []

                drawing_items = []

                current_ids = set()
                new_ids = set()

                video_time = round(n / fps, 4)

                returned_boxes = (
                    len(result.boxes)
                    if result.boxes is not None
                    else 0
                )

                tracked_people = 0

                # Remove expired visualization colours

                for tid, (_, event_frame) in list(
                    recent_events.items()
                ):

                    if (
                        n - event_frame
                        >= event_display_frames
                    ):

                        recent_events.pop(tid, None)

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
                        result.boxes.id.int().cpu().tolist()
                    )

                    confidences = (
                        result.boxes.conf.cpu().tolist()
                    )

                    tracked_people = len(ids)

                    for box, tid, confidence in zip(
                        boxes,
                        ids,
                        confidences
                    ):

                        x1, y1, x2, y2 = map(
                            float,
                            box
                        )

                        # Original bottom-centre point

                        point = (
                            (x1 + x2) / 2,
                            y2
                        )

                        current_ids.add(tid)

                        # ==========================
                        # TRACKING STATUS
                        # ==========================

                        previous_frame = last_seen.get(tid)

                        if previous_frame is None:

                            tracking_status = "NEW"
                            gap_frames = 0

                            new_ids.add(tid)

                        else:

                            gap_frames = (
                                n - previous_frame
                            )

                            tracking_status = (
                                "REAPPEARED"
                                if gap_frames > 1
                                else "CONTINUOUS"
                            )

                        last_seen[tid] = n

                        seen_ids.add(tid)

                        # ==========================
                        # STATE BEFORE UPDATE
                        # ==========================

                        old_state = counter.tracks.get(tid)

                        if old_state is not None:

                            zone_before = counter.zone(
                                old_state
                            )

                            armed_before = (
                                old_state["armed"] or ""
                            )

                            pending_before = (
                                old_state["pending"] or ""
                            )

                        else:

                            zone_before = "NEW_STATE"

                            armed_before = ""
                            pending_before = ""

                        # Clear old display colour when
                        # the counter resets a track.

                        if (
                            old_state is None
                            or gap_frames > counter.max_bridge
                        ):

                            recent_events.pop(tid, None)

                        # ==========================
                        # UPDATE GATE COUNTER
                        # ==========================

                        events = counter.update(
                            tid,
                            point,
                            n
                        )

                        # ==========================
                        # STATE AFTER UPDATE
                        # ==========================

                        new_state = counter.tracks[tid]

                        smoothed = new_state["p"]

                        zone_after = counter.zone(
                            new_state
                        )

                        distance_a = counter.distance(
                            "A",
                            smoothed
                        )

                        distance_b = counter.distance(
                            "B",
                            smoothed
                        )

                        raw_distance_a = counter.distance(
                            "A",
                            point
                        )

                        raw_distance_b = counter.distance(
                            "B",
                            point
                        )

                        # ==========================
                        # TRACK DIAGNOSTICS
                        # ==========================

                        track_logger.writerow({

                            "frame": n,

                            "video_time_s": video_time,

                            "track_id": tid,

                            "confidence": round(
                                confidence, 4
                            ),

                            "x1": round(x1, 2),
                            "y1": round(y1, 2),
                            "x2": round(x2, 2),
                            "y2": round(y2, 2),

                            "raw_x": round(point[0], 2),
                            "raw_y": round(point[1], 2),

                            "smoothed_x": round(
                                smoothed[0], 2
                            ),

                            "smoothed_y": round(
                                smoothed[1], 2
                            ),

                            "raw_distance_a": round(
                                raw_distance_a, 2
                            ),

                            "raw_distance_b": round(
                                raw_distance_b, 2
                            ),

                            "distance_a": round(
                                distance_a, 2
                            ),

                            "distance_b": round(
                                distance_b, 2
                            ),

                            "stable_side_a":
                                new_state["lines"]["A"]["stable"],

                            "stable_side_b":
                                new_state["lines"]["B"]["stable"],

                            "zone_before": zone_before,

                            "zone_after": zone_after,

                            "armed_before": armed_before,

                            "armed_after":
                                new_state["armed"] or "",

                            "pending_before": pending_before,

                            "pending_after":
                                new_state["pending"] or "",

                            "gap_frames": gap_frames,

                            "gap_seconds": round(
                                gap_frames / fps, 4
                            ),

                            "tracking_status": tracking_status,

                            "events": ";".join(events),

                            "entries": counter.entries,

                            "exits": counter.exits
                        })

                        # ==========================
                        # SUCCESSFUL CROSSINGS
                        # ==========================

                        for event in events:

                            frame_events.append(
                                (tid, event)
                            )

                            # Store confirmed event only
                            # for visualization purposes.

                            recent_events[tid] = (
                                event,
                                n
                            )

                            print(
                                f"[{video_time:.2f}s] "
                                f"{event} | ID: {tid} | "
                                f"Entries: {counter.entries} | "
                                f"Exits: {counter.exits}",
                                flush=True
                            )

                        # ==========================
                        # SELECT BOUNDING BOX COLOUR
                        # ==========================

                        if events:

                            color = (
                                COLOR_ENTRY
                                if events[-1] == "ENTRY"
                                else COLOR_EXIT
                            )

                        elif new_state["pending"] is not None:

                            # First line crossed.
                            # Waiting for the second.

                            recent_events.pop(tid, None)

                            color = COLOR_PENDING

                        elif tid in recent_events:

                            event, _ = recent_events[tid]

                            color = (
                                COLOR_ENTRY
                                if event == "ENTRY"
                                else COLOR_EXIT
                            )

                        else:

                            color = COLOR_TRACKING

                        # Keep ID and confidence label

                        class_name = result.names.get(
                            0,
                            "person"
                        )

                        label = (
                            f"id:{tid} "
                            f"{class_name} "
                            f"{confidence:.2f}"
                        )

                        bounds = clip_box(
                            frame,
                            (x1, y1, x2, y2)
                        )

                        if bounds is not None:

                            drawing_items.append((

                                bounds,

                                color,

                                label,

                                smoothed
                            ))

                # ==============================
                # DETECTIONS WITHOUT TRACK IDs
                # ==============================

                elif (
                    result.boxes is not None
                    and returned_boxes > 0
                ):

                    boxes = (
                        result.boxes.xyxy.cpu().numpy()
                    )

                    confidences = (
                        result.boxes.conf.cpu().tolist()
                    )

                    for box, confidence in zip(
                        boxes,
                        confidences
                    ):

                        bounds = clip_box(
                            frame,
                            box
                        )

                        if bounds is None:
                            continue

                        class_name = result.names.get(
                            0,
                            "person"
                        )

                        label = (
                            f"{class_name} "
                            f"{confidence:.2f}"
                        )

                        drawing_items.append((
                            bounds,
                            COLOR_TRACKING,
                            label,
                            None
                        ))

                # ==============================
                # DISAPPEARING / REAPPEARING IDs
                # ==============================

                disappeared_ids = (
                    previous_ids - current_ids
                )

                reappeared_ids = (
                    current_ids
                    - previous_ids
                    - new_ids
                )

                counter.expire(n)

                pending_crossings = sum(

                    state["pending"] is not None

                    for state in counter.tracks.values()
                )

                # ==============================
                # FRAME DIAGNOSTICS
                # ==============================

                frame_logger.writerow({

                    "frame": n,

                    "video_time_s": video_time,

                    "returned_boxes": returned_boxes,

                    "tracked_people": tracked_people,

                    "boxes_without_id":
                        returned_boxes - tracked_people,

                    "visible_ids":
                        format_ids(current_ids),

                    "new_ids":
                        format_ids(new_ids),

                    "disappeared_ids":
                        format_ids(disappeared_ids),

                    "reappeared_ids":
                        format_ids(reappeared_ids),

                    "frame_events": ";".join(
                        f"{tid}:{event}"
                        for tid, event in frame_events
                    ),

                    "active_counter_tracks":
                        len(counter.tracks),

                    "pending_crossings":
                        pending_crossings,

                    "entries": counter.entries,

                    "exits": counter.exits
                })

                previous_ids = current_ids.copy()

                # ==============================
                # DRAW TRANSPARENT BOX FILLS
                # ==============================

                for bounds, color, _, _ in drawing_items:

                    fill_tracking_box(
                        frame,
                        bounds,
                        color
                    )

                # ==============================
                # DRAW ORIGINAL VIRTUAL GATES
                # ==============================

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

                # ==============================
                # DRAW BOX BORDERS AND LABELS
                # ==============================

                for (
                    bounds,
                    color,
                    label,
                    smoothed
                ) in drawing_items:

                    draw_tracking_box(
                        frame,
                        bounds,
                        color,
                        label
                    )

                # ==============================
                # DRAW SMOOTHED TRACKING POINTS
                # ==============================

                for _, _, _, smoothed in drawing_items:

                    if smoothed is None:
                        continue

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

                # ==============================
                # TOP-LEFT INFORMATION PANEL
                # ==============================

                draw_information_panel(

                    frame,

                    active_tracks=len(current_ids),

                    entries=counter.entries,

                    exits=counter.exits
                )

                # ==============================
                # SAVE PROCESSED FRAME
                # ==============================

                writer.write(frame)

                # ==============================
                # SAVE EVENT SNAPSHOTS
                # ==============================

                for tid, event in frame_events:

                    snapshot_path = snapshot_dir / (
                        f"{n:06d}_{tid}_{event}.jpg"
                    )

                    if not cv2.imwrite(
                        str(snapshot_path),
                        frame
                    ):

                        raise RuntimeError(
                            "Failed to save event snapshot"
                        )

                    event_rows.append((
                        tid,
                        event,
                        n,
                        video_time,
                        str(snapshot_path)
                    ))

                processed_frames += 1

                # ==============================
                # TERMINAL PROCESSING PROGRESS
                # ==============================

                if (
                    processed_frames == 1
                    or processed_frames % 300 == 0
                ):

                    elapsed = max(
                        perf_counter() - start_time,
                        0.001
                    )

                    processing_fps = (
                        processed_frames / elapsed
                    )

                    if total_frames > 0:

                        progress = min(

                            100,

                            processed_frames
                            / total_frames * 100
                        )

                        progress_text = (
                            f"{processed_frames}/{total_frames} "
                            f"({progress:.1f}%)"
                        )

                    else:

                        progress_text = str(
                            processed_frames
                        )

                    print(
                        f"Progress: {progress_text} | "
                        f"Video time: {video_time:.2f}s | "
                        f"Processing FPS: {processing_fps:.2f} | "
                        f"Entries: {counter.entries} | "
                        f"Exits: {counter.exits}",
                        flush=True
                    )

                    gate_file.flush()
                    track_file.flush()
                    frame_file.flush()

    finally:

        counter.logger = None

        writer.release()

    if processed_frames == 0:

        raise RuntimeError(
            "No video frames processed"
        )

    # ==========================================
    # FINAL PROCESSING SUMMARY
    # ==========================================

    elapsed = perf_counter() - start_time

    print("\n" + "=" * 60, flush=True)
    print("VISIONTRACK PROCESSING COMPLETED", flush=True)
    print("=" * 60, flush=True)

    print(
        f"Entries: {counter.entries}",
        flush=True
    )

    print(
        f"Exits: {counter.exits}",
        flush=True
    )

    print(
        f"Total crossings: "
        f"{counter.entries + counter.exits}",
        flush=True
    )

    print(
        f"Distinct tracking IDs: {len(seen_ids)}",
        flush=True
    )

    print(
        f"Processed frames: {processed_frames}",
        flush=True
    )

    print(
        f"Processing time: {elapsed:.2f} seconds",
        flush=True
    )

    print(
        f"Average processing FPS: "
        f"{processed_frames / max(elapsed, 0.001):.2f}",
        flush=True
    )

    print(
        f"EMA smoothing: {counter.alpha}",
        flush=True
    )

    print(
        f"Gate diagnostics: {gate_log_path}",
        flush=True
    )

    print(
        f"Track diagnostics: {track_log_path}",
        flush=True
    )

    print(
        f"Frame diagnostics: {frame_log_path}",
        flush=True
    )

    print("=" * 60, flush=True)

    # ==========================================
    # RETURN RESULTS TO FASTAPI
    # ==========================================

    return {
        "entries": counter.entries,
        "exits": counter.exits,
        "distinct_track_ids": len(seen_ids),
        "processed_frames": processed_frames,
        "output_path": str(output_path),
        "events": event_rows
    }