from pathlib import Path
from uuid import uuid4
from fastapi.staticfiles import StaticFiles
from app.analytics import get_run_analytics
from contextlib import closing
from app.tracking import process_video
from app.auto_gate import suggest_gate
import cv2
import csv
import io
from fastapi.responses import Response
import numpy as np 
from threading import Lock
import subprocess
from fastapi.responses import FileResponse

from app.schemas import GateSchema
from app.calibrate_gate import (
    read_frame,
    load_gate,
    save_gate,
    valid_gate
)

gate_lock = Lock()

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from app.database import connect_db


ROOT = Path(__file__).resolve().parents[1]

TRACKER_PATH = ROOT / "tracker/custom_botsort.yaml"

gpu_lock = Lock()

UPLOAD_DIR = ROOT / "data/uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm"}
MAX_SIZE = 500 * 1024 * 1024

app = FastAPI(
    title="VisionTrack API",
    description="AI-powered visitor tracking and analytics",
    version="1.0.0"
)

MODELS = {
    "pretrained": ROOT / "models/weights/yolo26n.pt",

    "finetuned": ROOT / (
        "runs/training/yolo26n_finetune_v1/weights/best.pt"
    )
}


# ==========================================
# HOME API
# ==========================================

@app.get("/")
def home():
    return {
        "application": "VisionTrack",
        "status": "running"
    }


# ==========================================
# AVAILABLE MODELS
# ==========================================

@app.get("/api/models")
def get_models():
    return {
        "default": "pretrained",
        "models": [
            {
                "id": name,
                "available": path.is_file()
            }
            for name, path in MODELS.items()
        ]
    }


# ==========================================
# VIDEO UPLOAD
# ==========================================

@app.post("/api/upload", status_code=201)
def upload_video(
    video: UploadFile = File(...),
    model_name: str = Form("pretrained"),
    camera_name: str = Form("")
):

    # Validate model selection
    if model_name not in MODELS:
        raise HTTPException(400, "Invalid model selection")

    if not MODELS[model_name].is_file():
        raise HTTPException(400, "Model weights unavailable")

    # Validate file extension
    filename = Path(video.filename or "").name
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Unsupported video format")

    # Generate a unique processing session
    run_id = uuid4().hex

    camera_name = camera_name.strip() or run_id

    video_path = UPLOAD_DIR / f"{run_id}{extension}"

    size = 0

    try:

        # Save video in chunks
        with video_path.open("wb") as output:

            while chunk := video.file.read(1024 * 1024):

                size += len(chunk)

                if size > MAX_SIZE:
                    raise HTTPException(
                        413, "Video exceeds 500 MB"
                    )

                output.write(chunk)

        if size == 0:
            raise HTTPException(400, "Empty video file")

        # Register processing session in SQLite
        conn = connect_db()

        try:

            conn.execute("""
                INSERT INTO processing_runs (
                    id, video_name, video_path,
                    camera_name, model_name, status
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                filename,
                str(video_path),
                camera_name,
                model_name,
                "pending"
            ))

            conn.commit()

        finally:
            conn.close()

    except Exception:

        video_path.unlink(missing_ok=True)
        raise

    finally:

        video.file.close()

    return {
        "message": "Video uploaded successfully",
        "run_id": run_id,
        "video_name": filename,
        "camera_name": camera_name,
        "model_name": model_name,
        "status": "pending",
        "size_mb": round(size / (1024 * 1024), 2)
    }


# ==========================================
# VIDEO FRAME PREVIEW (UPDATED)
# ==========================================

@app.get("/api/runs/{run_id}/preview")
def get_video_preview(run_id: str, frame: int = 0):

    run = get_run(run_id)

    video_path = Path(run["video_path"])

    if not video_path.is_file():
        raise HTTPException(404, "Video file not found")

    cap = cv2.VideoCapture(str(video_path))

    try:

        if not cap.isOpened():

            raise HTTPException(
                422,
                "Unable to open video"
            )

        # Retrieve video metadata
        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_count = cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        # Validate metadata before conversion
        if (
            not np.isfinite(fps)
            or fps <= 0
            or not np.isfinite(frame_count)
            or frame_count < 1
        ):

            raise HTTPException(
                422,
                "Invalid video metadata"
            )

        total_frames = int(frame_count)

        duration = total_frames / fps

        # Validate selected frame
        if frame < 0 or frame >= total_frames:

            raise HTTPException(
                400,
                f"Frame number must be between 0 and {total_frames - 1}"
            )

        # Seek to selected frame
        if frame > 0:

            seek_success = cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame
            )

            if not seek_success:

                raise HTTPException(
                    422,
                    "Unable to seek to selected frame"
                )

        # Read selected video frame
        success, image = cap.read()

    finally:

        cap.release()

    if not success or image is None:

        raise HTTPException(
            422,
            "Unable to read selected frame"
        )

    # Convert selected frame to JPEG
    success, encoded = cv2.imencode(
        ".jpg",
        image
    )

    if not success:

        raise HTTPException(
            500,
            "Unable to generate preview"
        )

    # Return preview and video metadata
    return Response(
        content=encoded.tobytes(),
        media_type="image/jpeg",
        headers={
            "X-Frame-Number": str(frame),
            "X-Total-Frames": str(total_frames),
            "X-FPS": str(fps),
            "X-Duration": str(duration),
            "X-Timestamp": str(frame / fps),
            "Cache-Control": "no-store"
        }
    )


# ==========================================
# RETRIEVE PROCESSING SESSION
# ==========================================

def get_run(run_id):

    conn = connect_db()

    try:

        run = conn.execute("""
            SELECT *
            FROM processing_runs
            WHERE id = ?
        """, (run_id,)).fetchone()

    finally:

        conn.close()

    if run is None:

        raise HTTPException(
            404,
            "Processing session not found"
        )

    return dict(run)


# ==========================================
# REFERENCE FRAME FOR GATE COORDINATES
# ==========================================

def get_run_frame(run):

    try:

        frame = read_frame(run["video_path"])

    except RuntimeError:

        raise HTTPException(
            422,
            "Unable to read video"
        )

    h, w = frame.shape[:2]

    if w < 2 or h < 2:

        raise HTTPException(
            422,
            "Invalid frame dimensions"
        )

    return frame


# ==========================================
# RETRIEVE SAVED GATE
# ==========================================

@app.get("/api/runs/{run_id}/gate")
def get_saved_gate(run_id: str):

    run = get_run(run_id)
    frame = get_run_frame(run)

    h, w = frame.shape[:2]

    with gate_lock:

        lines = load_gate(
            run["camera_name"],
            w,
            h
        )

    return {
        "run_id": run_id,
        "camera_name": run["camera_name"],
        "width": w,
        "height": h,
        "calibrated": lines is not None,
        "lines": (
            (lines / [w - 1, h - 1]).tolist()
            if lines is not None else None
        )
    }


# ==========================================
# SAVE MANUAL GATE
# ==========================================

@app.put("/api/runs/{run_id}/gate")
def save_manual_gate(run_id: str, gate: GateSchema):

    run = get_run(run_id)

    if run["status"] != "pending":

        raise HTTPException(
            409,
            "Run is no longer pending"
        )

    frame = get_run_frame(run)

    h, w = frame.shape[:2]

    # Convert normalized coordinates to pixels
    lines = np.asarray(
        [gate.line_a, gate.line_b],
        dtype=float
    )

    lines = np.rint(
        lines * [w - 1, h - 1]
    ).astype(int)

    # Validate gate geometry
    if not valid_gate(lines):

        raise HTTPException(
            422,
            "Gate lines must be distinct and non-crossing"
        )

    # Save calibration for this camera
    with gate_lock:

        save_gate(
            run["camera_name"],
            frame,
            lines
        )

    return {
        "message": "Gate saved successfully",
        "run_id": run_id,
        "camera_name": run["camera_name"],
        "lines": (lines / [w - 1, h - 1]).tolist()
    }


# ==========================================
# AUTOMATIC GATE SUGGESTION
# ==========================================

@app.post("/api/runs/{run_id}/suggest-gate")
def suggest_automatic_gate(run_id: str):

    run = get_run(run_id)

    if run["status"] != "pending":

        raise HTTPException(
            409,
            "Run is no longer pending"
        )

    frame = get_run_frame(run)

    h, w = frame.shape[:2]

    model_path = MODELS.get(run["model_name"])

    if model_path is None or not model_path.is_file():

        raise HTTPException(
            400,
            "Model weights unavailable"
        )

    if not TRACKER_PATH.is_file():

        raise HTTPException(
            500,
            "Tracker configuration missing"
        )

    # Prevent simultaneous GPU operations
    if not gpu_lock.acquire(blocking=False):

        raise HTTPException(
            409,
            "GPU is busy"
        )

    try:

        lines = suggest_gate(
            video=Path(run["video_path"]),
            model_path=model_path,
            tracker_path=TRACKER_PATH,
            seconds=30,
            device=0
        )

    finally:

        gpu_lock.release()

    if lines is None:

        return {
            "run_id": run_id,
            "suggested": False,
            "lines": None,
            "message": "Insufficient evidence. Draw gate manually."
        }

    return {
        "run_id": run_id,
        "suggested": True,
        "lines": (lines / [w - 1, h - 1]).tolist(),
        "message": "Gate suggested. Please review and confirm."
    }


# ==========================================
# START VIDEO PROCESSING
# ==========================================

@app.post("/api/runs/{run_id}/process")
def start_processing(run_id: str):

    if not gpu_lock.acquire(blocking=False):

        raise HTTPException(
            409,
            "GPU is busy"
        )

    try:

        run = get_run(run_id)

        if run["status"] != "pending":

            raise HTTPException(
                409,
                "Run is no longer pending"
            )

        frame = get_run_frame(run)

        h, w = frame.shape[:2]

        with gate_lock:

            lines = load_gate(
                run["camera_name"],
                w,
                h
            )

        if lines is None:

            raise HTTPException(
                400,
                "Calibrate the gate first"
            )

        model_path = MODELS[run["model_name"]]

        output_path = (
            ROOT / "runs/processing" / run_id / "processed.mp4"
        )

        with closing(connect_db()) as conn, conn:

            conn.execute("""
                UPDATE processing_runs
                SET status = 'processing'
                WHERE id = ?
            """, (run_id,))

        try:

            result = process_video(
                video_path=run["video_path"],
                model_path=model_path,
                tracker_path=TRACKER_PATH,
                lines=lines,
                output_path=output_path
            )

            with closing(connect_db()) as conn, conn:

                conn.executemany("""
                    INSERT INTO crossing_events (
                        run_id, track_id, event_type,
                        frame_number, video_time_s, snapshot_path
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                """, [
                    (run_id, *event)
                    for event in result["events"]
                ])

                conn.execute("""
                    UPDATE processing_runs
                    SET status = 'completed', output_path = ?
                    WHERE id = ?
                """, (
                    result["output_path"],
                    run_id
                ))

        except Exception as exc:

            output_path.unlink(missing_ok=True)

            with closing(connect_db()) as conn, conn:

                conn.execute("""
                    UPDATE processing_runs
                    SET status = 'failed', error = ?
                    WHERE id = ?
                """, (
                    str(exc),
                    run_id
                ))

            raise HTTPException(
                500,
                str(exc)
            )

        return {
            "run_id": run_id,
            "status": "completed",
            "entries": result["entries"],
            "exits": result["exits"],
            "distinct_track_ids": result["distinct_track_ids"],
            "processed_frames": result["processed_frames"]
        }

    finally:

        gpu_lock.release()


# ==========================================
# PROCESSING STATUS
# ==========================================

@app.get("/api/runs/{run_id}")
def get_processing_status(run_id: str):

    run = get_run(run_id)

    with closing(connect_db()) as conn:

        counts = conn.execute("""
            SELECT
                COUNT(CASE WHEN event_type = 'ENTRY' THEN 1 END) AS entries,
                COUNT(CASE WHEN event_type = 'EXIT' THEN 1 END) AS exits
            FROM crossing_events
            WHERE run_id = ?
        """, (run_id,)).fetchone()

    return {
        "run_id": run_id,
        "video_name": run["video_name"],
        "camera_name": run["camera_name"],
        "model_name": run["model_name"],
        "status": run["status"],
        "entries": counts["entries"],
        "exits": counts["exits"],
        "error": run["error"]
    }


# ==========================================
# CROSSING EVENTS
# ==========================================

@app.get("/api/runs/{run_id}/events")
def get_crossing_events(run_id: str):

    get_run(run_id)

    with closing(connect_db()) as conn:

        events = conn.execute("""
            SELECT id, track_id, event_type,
                   frame_number, video_time_s, snapshot_path
            FROM crossing_events
            WHERE run_id = ?
            ORDER BY frame_number, id
        """, (run_id,)).fetchall()

    event_list = []

    for event in events:

        item = dict(event)

        snapshot_path = item.pop("snapshot_path")

        item["snapshot_url"] = (
            f"/api/runs/{run_id}/events/{item['id']}/snapshot"
            if snapshot_path and Path(snapshot_path).is_file()
            else None
        )

        event_list.append(item)

    return {
        "run_id": run_id,
        "total_events": len(event_list),
        "events": event_list
    }


# ==========================================
# PROCESSED VIDEO
# ==========================================

video_lock = Lock()


@app.get("/api/runs/{run_id}/video")
def get_processed_video(run_id: str):

    run = get_run(run_id)

    if run["status"] != "completed":

        raise HTTPException(
            409,
            "Processing not completed"
        )

    if not run["output_path"]:

        raise HTTPException(
            404,
            "Output video not found"
        )

    original = Path(run["output_path"])

    if not original.is_file():

        raise HTTPException(
            404,
            "Output video not found"
        )

    browser_video = original.parent / "browser.mp4"

    temporary = original.parent / "browser_temp.mp4"

    with video_lock:

        # Convert only once
        if not browser_video.exists():

            try:

                subprocess.run([
                    "ffmpeg",
                    "-y",
                    "-i", str(original),
                    "-c:v", "libx264",
                    "-preset", "fast",
                    "-crf", "23",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    "-an",
                    str(temporary)

                ], check=True, capture_output=True)

                temporary.replace(browser_video)

            except FileNotFoundError:

                raise HTTPException(
                    500,
                    "FFmpeg not installed"
                )

            except subprocess.CalledProcessError:

                raise HTTPException(
                    500,
                    "Video conversion failed"
                )

            finally:

                temporary.unlink(missing_ok=True)

    return FileResponse(
        path=str(browser_video),
        media_type="video/mp4"
    )


# ==========================================
# EVENT SNAPSHOTS
# ==========================================

@app.get("/api/runs/{run_id}/events/{event_id}/snapshot")
def get_event_snapshot(run_id: str, event_id: int):

    with closing(connect_db()) as conn:

        event = conn.execute("""
            SELECT snapshot_path
            FROM crossing_events
            WHERE run_id = ? AND id = ?
        """, (
            run_id,
            event_id
        )).fetchone()

    if event is None or not event["snapshot_path"]:

        raise HTTPException(
            404,
            "Snapshot not found"
        )

    path = Path(event["snapshot_path"])

    if not path.is_file():

        raise HTTPException(
            404,
            "Snapshot file not found"
        )

    return FileResponse(
        path=str(path),
        media_type="image/jpeg"
    )


# ==========================================
# VISITOR ANALYTICS
# ==========================================

@app.get("/api/runs/{run_id}/analytics")
def get_analytics(run_id: str):

    run = get_run(run_id)

    if run["status"] != "completed":

        raise HTTPException(
            409,
            "Processing not completed"
        )

    return get_run_analytics(run_id)


# ==========================================
# CSV EXPORT
# ==========================================

@app.get("/api/runs/{run_id}/export")
def export_csv(run_id: str):

    run = get_run(run_id)

    if run["status"] != "completed":

        raise HTTPException(
            409,
            "Processing not completed"
        )

    with closing(connect_db()) as conn:

        events = conn.execute("""
            SELECT id, track_id, event_type,
                   frame_number, video_time_s
            FROM crossing_events
            WHERE run_id = ?
            ORDER BY frame_number, id
        """, (run_id,)).fetchall()

    buffer = io.StringIO()

    writer = csv.writer(buffer)

    writer.writerow([
        "Event ID",
        "Track ID",
        "Event Type",
        "Frame Number",
        "Video Time (seconds)"
    ])

    for event in events:

        writer.writerow(tuple(event))

    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                f'attachment; filename="visiontrack_{run_id}.csv"'
        }
    )


# ==========================================
# FRONTEND CONFIGURATION
# ==========================================

FRONTEND_DIR = ROOT / "frontend"

app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="static"
)


# ==========================================
# FRONTEND HOME PAGE
# ==========================================

@app.get("/dashboard")
def dashboard():

    return FileResponse(
        str(FRONTEND_DIR / "index.html")
    )