import csv
import os
import shutil
import subprocess
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import List

import cv2
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.backend.gallery import Gallery
from src.backend.recognition import FaceService
from src.backend.utils import project_root
from src.preprocessing import IMAGE_DIR, SPLITS_DIR

PROJECT_DIR = project_root()
WEIGHTS_PATH = PROJECT_DIR / "models" / "best_model.pth"
CONFIG_PATH = PROJECT_DIR / "models" / "config.json"
GALLERY_DIR = PROJECT_DIR / "gallery"
VIDEO_DIR = PROJECT_DIR / "results" / "videos"
FRONTEND_DIR = PROJECT_DIR / "frontend"
LFW_RAW_DIR = PROJECT_DIR / "data" / "lfw" / "lfw-deepfunneled"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
MAX_LFW_ENROLL_IMAGES = 50
DEFAULT_CORS_ORIGINS = (
    "http://localhost:8000",
    "http://127.0.0.1:8000",
)


class LFWEnrollmentRequest(BaseModel):
    image_numbers: List[int]


class RecognitionThresholdRequest(BaseModel):
    recognition_threshold: float


@lru_cache(maxsize=1)
def lfw_identity_counts():
    metadata_path = SPLITS_DIR / "lfw_allnames.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"LFW identity metadata is missing: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file)
        if not {"name", "images"} <= set(rows.fieldnames or ()):
            raise ValueError("lfw_allnames.csv must contain name and images columns.")
        return {
            row["name"]: int(row["images"])
            for row in rows
            if row["name"] and row["images"]
        }


def lfw_image_path(identity, image_number):
    counts = lfw_identity_counts()
    if identity not in counts:
        raise HTTPException(status_code=404, detail="LFW identity was not found.")
    if image_number < 1 or image_number > counts[identity]:
        raise HTTPException(status_code=404, detail="LFW image number was not found.")
    identity_dir = (IMAGE_DIR / identity).resolve()
    raw_identity_dir = (LFW_RAW_DIR / identity).resolve()
    if identity_dir.parent != IMAGE_DIR.resolve() or raw_identity_dir.parent != LFW_RAW_DIR.resolve():
        raise HTTPException(status_code=404, detail="LFW identity was not found.")
    aligned_path = identity_dir / f"{identity}_{image_number:04d}.jpg"
    if aligned_path.is_file():
        return aligned_path
    raw_path = raw_identity_dir / f"{identity}_{image_number:04d}.jpg"
    if raw_path.is_file():
        return raw_path
    if not raw_path.is_file():
        raise HTTPException(status_code=404, detail="LFW image file is missing.")


def find_ffmpeg():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    for directory in (
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages",
        Path("C:/Tools/ffmpeg/bin"),
        Path("C:/ffmpeg/bin"),
        Path("C:/Program Files/ffmpeg/bin"),
    ):
        if not directory.exists():
            continue
        matches = list(directory.rglob("ffmpeg.exe"))
        if matches:
            return str(matches[0])
    return None



def configured_cors_origins():
    configured = os.environ.get("IDENTIX_CORS_ORIGINS")
    if configured is None:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [origin.strip() for origin in configured.split(",") if origin.strip()]
    if not origins or "*" in origins:
        raise ValueError("IDENTIX_CORS_ORIGINS must contain explicit origins, not '*'.")
    return origins


@asynccontextmanager
async def lifespan(application):
    if not WEIGHTS_PATH.exists():
        raise RuntimeError(f"Missing model weights: {WEIGHTS_PATH}")
    if not CONFIG_PATH.exists():
        raise RuntimeError(f"Missing model configuration: {CONFIG_PATH}")
    application.state.gallery = Gallery(GALLERY_DIR)
    application.state.face_service = FaceService(
        WEIGHTS_PATH,
        CONFIG_PATH,
    )
    application.state.gallery.active_model_fingerprint = (
        application.state.face_service.model_fingerprint
    )
    application.state.device = str(application.state.face_service.device)
    yield


app = FastAPI(
    title="IDentix AI",
    description="Custom LFW face-embedding recognition API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=configured_cors_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount(
    "/frontend",
    StaticFiles(directory=FRONTEND_DIR, html=True),
    name="frontend",
)
app.mount(
    "/processed-video",
    StaticFiles(directory=VIDEO_DIR),
    name="processed-video",
)


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/frontend/")


def read_upload(upload):
    if not upload or not upload.filename:
        raise HTTPException(status_code=400, detail="An image or video file is required.")
    return upload


@app.get("/health")
def health():
    face_service = getattr(app.state, "face_service", None)
    return {
        "status": "ok",
        "model_loaded": face_service is not None,
        "device": getattr(app.state, "device", "unknown"),
        "recognition_threshold": (
            face_service.threshold if face_service is not None else None
        ),
    }


@app.put("/settings/threshold")
def set_recognition_threshold(request: RecognitionThresholdRequest):
    threshold = float(request.recognition_threshold)
    if not 0.0 <= threshold <= 2.0:
        raise HTTPException(
            status_code=400,
            detail="Recognition threshold must be between 0.0 and 2.0.",
        )
    face_service = getattr(app.state, "face_service", None)
    if face_service is None:
        raise HTTPException(status_code=503, detail="The recognition model is not loaded.")
    face_service.threshold = threshold
    return {
        "status": "updated",
        "recognition_threshold": threshold,
    }


@app.get("/lfw/identities")
def search_lfw_identities(
    query: str = Query("", max_length=80),
    limit: int = Query(20, ge=1, le=50),
):
    try:
        counts = lfw_identity_counts()
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=500, detail=str(error))
    normalized_query = query.strip().casefold()
    matching = [
        name for name in counts
        if not normalized_query or normalized_query in name.casefold()
    ]
    matching.sort(key=lambda name: (-counts[name], name.casefold()))
    return {
        "identities": [
            {"identity": name, "image_count": counts[name]}
            for name in matching[:limit]
        ],
        "total": len(matching),
    }


@app.get("/lfw/identities/{identity}/images")
def list_lfw_identity_images(
    identity: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(24, ge=1, le=48),
):
    counts = lfw_identity_counts()
    if identity not in counts:
        raise HTTPException(status_code=404, detail="LFW identity was not found.")
    image_count = counts[identity]
    images = []
    for image_number in range(offset + 1, min(offset + limit, image_count) + 1):
        path = lfw_image_path(identity, image_number)
        images.append({
            "image_number": image_number,
            "filename": path.name,
            "url": f"/lfw/images/{identity}/{image_number}",
        })
    return {
        "identity": identity,
        "total": image_count,
        "offset": offset,
        "images": images,
    }


@app.get("/lfw/images/{identity}/{image_number}")
def get_lfw_image(identity: str, image_number: int):
    return FileResponse(lfw_image_path(identity, image_number), media_type="image/jpeg")


@app.post("/gallery/lfw/{identity}")
def enroll_lfw_identity(
    identity: str,
    request: LFWEnrollmentRequest,
):
    if not request.image_numbers:
        raise HTTPException(status_code=400, detail="Select at least one LFW image.")
    if len(request.image_numbers) > MAX_LFW_ENROLL_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Select no more than {MAX_LFW_ENROLL_IMAGES} images at a time.",
        )
    if len(set(request.image_numbers)) != len(request.image_numbers):
        raise HTTPException(status_code=400, detail="Duplicate image numbers were selected.")
    paths = [
        lfw_image_path(identity, image_number)
        for image_number in request.image_numbers
    ]

    try:
        embeddings = [
            app.state.face_service.embed_lfw_path(path)
            for path in paths
        ]
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    gallery = app.state.gallery
    was_enrolled = gallery.get_embeddings(identity) is not None
    for path, embedding in zip(paths, embeddings):
        gallery.enroll(
            identity,
            embedding,
            path.name,
            model_fingerprint=app.state.face_service.model_fingerprint,
        )
    return {
        "status": "added" if was_enrolled else "enrolled",
        "identity": identity,
        "added_images": len(embeddings),
        "embedding_count": len(gallery.get_embeddings(identity)),
    }


@app.post("/recognize/image")
async def recognize_image(file: UploadFile = File(...)):
    read_upload(file)
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    try:
        result = app.state.face_service.process_image(
            image_bytes,
            app.state.gallery,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return result


@app.post("/recognize/frame")
async def recognize_webcam_frame(
    file: UploadFile = File(...),
    frame_skip: int = Form(0),
):
    read_upload(file)
    if frame_skip < 0:
        raise HTTPException(status_code=400, detail="frame_skip cannot be negative.")
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded frame is empty.")
    try:
        return app.state.face_service.process_image(
            image_bytes,
            app.state.gallery,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.websocket("/recognize/webcam")
async def recognize_webcam(websocket: WebSocket, frame_skip: int = 0):
    await websocket.accept()
    if frame_skip < 0:
        await websocket.close(code=1008, reason="frame_skip cannot be negative.")
        return

    frame_index = 0
    processed_frames = 0
    skipped_frames = 0
    total_latency_ms = 0.0
    total_frame_processing_ms = 0.0
    wall_started = time.perf_counter()

    try:
        while True:
            frame_bytes = await websocket.receive_bytes()
            if frame_skip and frame_index % (frame_skip + 1) != 0:
                skipped_frames += 1
                frame_index += 1
                continue

            started = time.perf_counter()
            try:
                result = app.state.face_service.process_image(
                    frame_bytes,
                    app.state.gallery,
                )
            except ValueError as error:
                await websocket.send_json({
                    "error": str(error),
                    "processed_frames": processed_frames,
                    "skipped_frames": skipped_frames,
                })
                continue

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            total_latency_ms += elapsed_ms
            total_frame_processing_ms += elapsed_ms
            processed_frames += 1
            frame_index += 1
            wall_elapsed_ms = max(
                1.0,
                (time.perf_counter() - wall_started) * 1000.0,
            )
            fps = processed_frames * 1000.0 / wall_elapsed_ms

            await websocket.send_json({
                **result,
                "frame": frame_index,
                "processed_frames": processed_frames,
                "skipped_frames": skipped_frames,
                "fps": round(fps, 2),
                "frame_processing_latency_ms": round(elapsed_ms, 2),
            })
    except WebSocketDisconnect:
        return


@app.post("/enroll")
async def enroll_identity(
    name: str = Form(...),
    file: UploadFile = File(...),
):
    read_upload(file)
    name = " ".join(name.strip().split())
    if not name:
        raise HTTPException(status_code=400, detail="Identity name cannot be empty.")
    if name in app.state.gallery.list_names():
        raise HTTPException(
            status_code=409,
            detail=f"Identity '{name}' already exists. Use /gallery/{name}/images.",
        )

    image_bytes = await file.read()
    try:
        image = app.state.face_service.decode_image(image_bytes)
        boxes = app.state.face_service.detect_faces(image)
        if len(boxes) == 0:
            raise HTTPException(status_code=400, detail="No face detected in the image.")
        if len(boxes) > 1:
            raise HTTPException(
                status_code=400,
                detail="Enroll exactly one face. Multiple faces were detected.",
            )
        embeddings = app.state.face_service.embed_faces(image, boxes)
        app.state.gallery.enroll(
            name,
            embeddings[0],
            file.filename,
            model_fingerprint=app.state.face_service.model_fingerprint,
        )
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    return {
        "status": "enrolled",
        "identity": name,
        "embedding_count": 1,
    }


@app.post("/gallery/{name}/images")
async def add_identity_image(name: str, file: UploadFile = File(...)):
    read_upload(file)
    if name not in app.state.gallery.list_names():
        raise HTTPException(status_code=404, detail=f"Unknown identity '{name}'.")

    image_bytes = await file.read()
    try:
        image = app.state.face_service.decode_image(image_bytes)
        boxes = app.state.face_service.detect_faces(image)
        if len(boxes) != 1:
            raise HTTPException(
                status_code=400,
                detail=f"Expected exactly one face; detected {len(boxes)}.",
            )
        embeddings = app.state.face_service.embed_faces(image, boxes)
        app.state.gallery.enroll(
            name,
            embeddings[0],
            file.filename,
            model_fingerprint=app.state.face_service.model_fingerprint,
        )
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    return {
        "status": "added",
        "identity": name,
        "embedding_count": len(app.state.gallery.get_embeddings(name)),
    }


@app.get("/gallery")
def get_gallery():
    identities = app.state.gallery.identity_summary()
    return {
        "identity_count": len(identities),
        "embedding_count": sum(item["embedding_count"] for item in identities),
        "identities": identities,
    }


@app.delete("/gallery/stale")
def prune_stale_gallery_embeddings():
    face_service = getattr(app.state, "face_service", None)
    active_fingerprint = getattr(
        face_service,
        "model_fingerprint",
        None,
    )
    if not active_fingerprint:
        raise HTTPException(
            status_code=503,
            detail="No active model fingerprint is available.",
        )
    try:
        return app.state.gallery.prune_stale_embeddings(active_fingerprint)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.delete("/gallery/{name}")
def delete_identity(name: str):
    if app.state.gallery.delete(name):
        return {"status": "deleted", "identity": name}
    raise HTTPException(status_code=404, detail=f"Unknown identity '{name}'.")


@app.post("/recognize/video")
async def recognize_video(
    file: UploadFile = File(...),
    frame_skip: int = Form(2),
):
    read_upload(file)
    if frame_skip < 0:
        raise HTTPException(status_code=400, detail="frame_skip cannot be negative.")
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{suffix or 'unknown'}'.",
        )

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    input_path = VIDEO_DIR / f"upload_{int(time.time() * 1000)}{suffix}"
    output_name = f"processed_{int(time.time() * 1000)}"
    temporary_output = VIDEO_DIR / f"{output_name}.avi"
    output_path = VIDEO_DIR / f"{output_name}.mp4"
    max_video_bytes = 100 * 1024 * 1024
    uploaded_bytes = 0
    try:
        with input_path.open("wb") as buffer:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                uploaded_bytes += len(chunk)
                if uploaded_bytes > max_video_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds the 100 MB upload limit.",
                    )
                buffer.write(chunk)
    except HTTPException:
        input_path.unlink(missing_ok=True)
        raise
    except (OSError, RuntimeError) as error:
        input_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Uploaded video could not be saved: {error}",
        )
    if uploaded_bytes == 0:
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded video is empty.")

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded video could not be opened.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(temporary_output),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        input_path.unlink(missing_ok=True)
        temporary_output.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Processed video output could not be created.")

    processed_frames = 0
    skipped_frames = 0
    total_latency_ms = 0.0
    total_frame_processing_ms = 0.0
    recognized_ids: List[str] = []
    frame_index = 0

    try:
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break

                if frame_skip and frame_index % (frame_skip + 1) != 0:
                    skipped_frames += 1
                    writer.write(frame)
                    frame_index += 1
                    continue

                started = time.perf_counter()
                boxes = app.state.face_service.detect_faces(frame)
                embeddings = app.state.face_service.embed_faces(frame, boxes)
                for box, embedding in zip(boxes, embeddings):
                    result = app.state.face_service.recognize_embedding(
                        embedding,
                        app.state.gallery,
                    )
                    x, y, width_box, height_box = box
                    label = result["identity"]
                    if label != "Unknown":
                        recognized_ids.append(label)
                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + width_box, y + height_box),
                        (0, 255, 0) if result["status"] == "Recognized" else (0, 0, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"{label} {result['confidence']:.1f}%",
                        (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                    )

                elapsed_ms = (time.perf_counter() - started) * 1000.0
                total_latency_ms += elapsed_ms
                total_frame_processing_ms += elapsed_ms
                processed_frames += 1
                writer.write(frame)
                frame_index += 1
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            temporary_output.unlink(missing_ok=True)
            output_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500,
                detail=f"Video processing failed: {error}",
            )
    finally:
        capture.release()
        writer.release()
        input_path.unlink(missing_ok=True)

    if processed_frames == 0:
        temporary_output.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="The video contains no decodable frames.",
        )

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        temporary_output.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="FFmpeg executable was not found. Add FFmpeg to PATH and restart the backend.",
        )

    try:
        conversion = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(temporary_output),
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired as error:
        temporary_output.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=504,
            detail=f"FFmpeg conversion timed out after 300 seconds: {error}",
        )
    except OSError as error:
        temporary_output.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"FFmpeg could not be executed: {error}",
        )
    temporary_output.unlink(missing_ok=True)
    if conversion.returncode != 0:
        output_path.unlink(missing_ok=True)
        error_text = conversion.stderr.strip()
        raise HTTPException(
            status_code=500,
            detail=f"FFmpeg conversion failed: {error_text or 'Unknown FFmpeg error'}",
        )
    if not output_path.is_file() or output_path.stat().st_size == 0:
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="FFmpeg did not create a valid MP4 output.",
        )

    measured_fps = (
        processed_frames * 1000.0 / total_frame_processing_ms
        if total_frame_processing_ms > 0
        else 0.0
    )
    return {
        "processed_frames": processed_frames,
        "skipped_frames": skipped_frames,
        "fps": round(measured_fps, 2),
        "average_frame_processing_ms": round(
            total_frame_processing_ms / processed_frames,
            2,
        ),
        "average_recognition_latency_ms": round(
            total_latency_ms / processed_frames,
            2,
        ) if processed_frames else 0.0,
        "recognized_identity_names": sorted(set(recognized_ids)),
        "processed_video": str(output_path),
    }
