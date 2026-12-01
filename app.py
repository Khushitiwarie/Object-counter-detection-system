from __future__ import annotations

import asyncio
import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "my_model" / "my_model.pt"
SAMPLE_DIR = BASE_DIR / "image_Data"
STATIC_DIR = BASE_DIR / "static"

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_FASTENER_AREA_RATIO = 0.18

_FACE_ALT2 = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt2.xml")
)
_FACE_ALT = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt.xml")
)
_FACE_PROFILE = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_profileface.xml")
)
_FACE_DEFAULT = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
)
_EYE_CASCADE = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_eye_tree_eyeglasses.xml")
)

model_state: dict[str, Any] = {"model": None}
infer_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model weights not found at {MODEL_PATH}")
    model_state["model"] = YOLO(str(MODEL_PATH), task="detect")
    yield
    model_state["model"] = None


app = FastAPI(title="Fastener Detection & Classification System", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _detect_faces_scaled(image: Image.Image) -> list[tuple[float, float, float, float, bool]]:
    """Return face boxes (x1, y1, x2, y2, verified) in original image coordinates."""
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    target_w = 320.0
    scale = min(1.0, target_w / max(w, 1))
    sw = max(1, int(w * scale))
    sh = max(1, int(h * scale))
    small = cv2.resize(gray, (sw, sh)) if scale < 1.0 else gray
    eq = cv2.equalizeHist(small)
    inv = 1.0 / scale

    results: list[tuple[float, float, float, float, bool]] = []

    for clf in (_FACE_ALT2, _FACE_ALT):
        if not clf.empty():
            for fx, fy, fw, fh in clf.detectMultiScale(
                eq, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28)
            ):
                results.append((fx * inv, fy * inv, (fx + fw) * inv, (fy + fh) * inv, True))

    if not _FACE_PROFILE.empty():
        for fx, fy, fw, fh in _FACE_PROFILE.detectMultiScale(
            eq, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28)
        ):
            results.append((fx * inv, fy * inv, (fx + fw) * inv, (fy + fh) * inv, True))
        flipped = cv2.flip(eq, 1)
        for fx, fy, fw, fh in _FACE_PROFILE.detectMultiScale(
            flipped, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28)
        ):
            orig_x1 = sw - (fx + fw)
            orig_x2 = sw - fx
            results.append((orig_x1 * inv, fy * inv, orig_x2 * inv, (fy + fh) * inv, True))

    if not _FACE_DEFAULT.empty():
        for fx, fy, fw, fh in _FACE_DEFAULT.detectMultiScale(
            eq, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28)
        ):
            has_eyes = False
            if not _EYE_CASCADE.empty():
                roi = eq[fy : fy + fh, fx : fx + fw]
                has_eyes = len(_EYE_CASCADE.detectMultiScale(roi, 1.1, 3)) >= 1
            results.append((fx * inv, fy * inv, (fx + fw) * inv, (fy + fh) * inv, has_eyes))

    return results


def _is_face_or_oversized(
    bbox: list[float],
    img_w: int,
    img_h: int,
    faces: list[tuple[float, float, float, float, bool]],
) -> bool:
    """Filter out human faces and oversized background false positives."""
    x1, y1, x2, y2 = bbox
    box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    frame_area = float(max(1, img_w * img_h))
    area_ratio = box_area / frame_area

    if area_ratio > MAX_FASTENER_AREA_RATIO:
        return True

    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    for fx1, fy1, fx2, fy2, verified in faces:
        fw = fx2 - fx1
        fh = fy2 - fy1
        ex1 = fx1 - fw * 0.25
        ey1 = fy1 - fh * 0.25
        ex2 = fx2 + fw * 0.25
        ey2 = fy2 + fh * 0.35

        ix1 = max(x1, ex1)
        iy1 = max(y1, ey1)
        ix2 = min(x2, ex2)
        iy2 = min(y2, ey2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        overlap_ratio = inter / max(box_area, 1.0)
        center_inside = ex1 <= cx <= ex2 and ey1 <= cy <= ey2

        if (center_inside or overlap_ratio > 0.25) and (verified or area_ratio > 0.10):
            return True
    return False


def _run_inference(
    image: Image.Image,
    conf: float,
    iou: float,
    imgsz: int,
    agnostic_nms: bool,
    filter_faces: bool,
) -> dict[str, Any]:
    """Run synchronous YOLO prediction on a PIL image."""
    model = model_state["model"]
    if model is None:
        raise RuntimeError("Model is not loaded")

    t0 = time.perf_counter()
    results = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        agnostic_nms=agnostic_nms,
        verbose=False,
    )
    faces = _detect_faces_scaled(image) if filter_faces else []
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    boxes = results[0].boxes
    names = model.names
    detections: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for box in boxes:
        bbox = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        if filter_faces and _is_face_or_oversized(bbox, image.width, image.height, faces):
            continue

        cls_id = int(box.cls.item())
        cls_name = names.get(cls_id, str(cls_id))
        score = round(float(box.conf.item()), 4)
        detections.append(
            {
                "id": 0,
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": score,
                "bbox": bbox,
            }
        )
        counts[cls_name] = counts.get(cls_name, 0) + 1

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    for new_id, det in enumerate(detections):
        det["id"] = new_id

    sorted_counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    padded_faces = [
        [
            round(fx1 - (fx2 - fx1) * 0.25, 1),
            round(fy1 - (fy2 - fy1) * 0.25, 1),
            round(fx2 + (fx2 - fx1) * 0.25, 1),
            round(fy2 + (fy2 - fy1) * 0.35, 1),
        ]
        for fx1, fy1, fx2, fy2, verified in faces
        if verified
    ]

    return {
        "width": image.width,
        "height": image.height,
        "inference_ms": elapsed_ms,
        "total_objects": len(detections),
        "counts": sorted_counts,
        "detections": detections,
        "faces": padded_faces,
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/info")
async def get_info() -> dict[str, Any]:
    model = model_state["model"]
    classes = (
        [{"id": int(k), "name": v} for k, v in sorted(model.names.items())]
        if model is not None
        else []
    )
    samples: list[str] = []
    if SAMPLE_DIR.exists():
        samples = sorted(
            p.name
            for p in SAMPLE_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
        )

    return {
        "model_file": MODEL_PATH.name,
        "classes": classes,
        "sample_count": len(samples),
        "samples": samples,
    }


@app.get("/api/samples/{filename}")
async def get_sample_image(filename: str) -> FileResponse:
    target = (SAMPLE_DIR / filename).resolve()
    if not target.is_relative_to(SAMPLE_DIR.resolve()) or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(target)


@app.post("/api/detect")
async def detect_objects(
    file: UploadFile = File(...),
    conf: float = Form(0.45),
    iou: float = Form(0.55),
    imgsz: int = Form(640),
    agnostic_nms: bool = Form(True),
    filter_faces: bool = Form(True),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    clamped_conf = max(0.05, min(0.99, conf))
    clamped_iou = max(0.05, min(0.99, iou))
    clamped_imgsz = max(160, min(1280, imgsz))

    async with infer_lock:
        result = await asyncio.to_thread(
            _run_inference,
            pil_img,
            clamped_conf,
            clamped_iou,
            clamped_imgsz,
            agnostic_nms,
            filter_faces,
        )
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
