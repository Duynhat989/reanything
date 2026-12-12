"""REST API: remove objects using a saved mask template.

POST /v1/inpaint
  body: { "image_base64": "...", "mask_id": "1920x1080/logo_goc", "output_format": "png" }

POST /v1/inpaint/video
  body: { "video_path": "...", "mask_id": "..." }
  resp: { "task_id": "...", "status": "queued" }

GET /v1/tasks/{task_id}
  resp: { "task_id", "status", "progress", "message", "result"| "error" }
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from src.core import (
    INPAINT_CORNER_CROP_SIZE,
    device_label,
    get_device,
    list_devices,
    process_inpaint,
    set_device,
)
from src.mask_templates import (
    delete_template,
    get_template_by_id,
    list_all_templates,
    load_template,
    preview_thumbnail,
    rename_template,
    save_template,
)
from src.video_pipeline import (
    default_worker_count,
    extract_frame,
    probe_video,
    process_video_fixed_mask,
)

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
INPUTS_DIR = ROOT_DIR / "inputs"
WEB_DIR = ROOT_DIR / "web"
WEB_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_PATH = ROOT_DIR / "settings.json"

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
TaskStatus = Literal["queued", "running", "success", "failed"]

API_DESCRIPTION = """
Inpaint/remove objects from images (base64) or videos (local path) using a saved mask id.

Video processing is **async + polling**:
1. `POST /v1/inpaint/video` → nhận `task_id`
2. `GET /v1/tasks/{task_id}` → theo dõi tiến trình / thành công / thất bại

## curl examples

**Health**
```bash
curl http://127.0.0.1:8000/health
```

**List masks**
```bash
curl http://127.0.0.1:8000/v1/masks
```

**Submit video job**
```bash
curl -X POST http://127.0.0.1:8000/v1/inpaint/video \\
  -H "Content-Type: application/json" \\
  -d '{"video_path":"C:/path/to/video.mp4","mask_id":"1920x1080/veo_hd","max_workers":2}'
```

**Poll task**
```bash
curl http://127.0.0.1:8000/v1/tasks/<TASK_ID>
```

**Inpaint image** (sync)
```bash
curl -X POST http://127.0.0.1:8000/v1/inpaint \\
  -H "Content-Type: application/json" \\
  -d '{"image_base64":"<BASE64>","mask_id":"1920x1080/veo_hd","output_format":"png"}'
```

> Đổi `8000` thành port bạn đã bật ở sidebar.
"""

app = FastAPI(
    title="Remove Object API",
    version="1.2.0",
    description=API_DESCRIPTION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_tasks_lock = threading.Lock()
_tasks: dict[str, dict[str, Any]] = {}


class InpaintRequest(BaseModel):
    image_base64: str = Field(..., description="Full input image as base64 (raw or data URL)")
    mask_id: str = Field(..., description="Saved mask id, e.g. 1920x1080/logo_goc")
    output_format: Literal["png", "jpg", "jpeg"] = "png"
    device: Literal["auto", "cuda", "mps", "cpu"] | None = Field(
        default=None,
        description="Optional compute device. Omit to keep current server device.",
    )
    crop_size: int = Field(
        default=INPAINT_CORNER_CROP_SIZE,
        ge=0,
        le=4096,
        description="Bottom-right crop size in px (0 = full frame).",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "image_base64": "<BASE64_IMAGE>",
                    "mask_id": "1920x1080/veo_hd",
                    "output_format": "png",
                }
            ]
        }
    }


class InpaintResponse(BaseModel):
    image_base64: str
    width: int
    height: int
    mask_id: str
    mime: str
    elapsed_ms: int
    device: str


class VideoInpaintRequest(BaseModel):
    video_path: str = Field(..., description="Absolute/local path to input video file")
    mask_id: str = Field(..., description="Saved mask id, e.g. 1920x1080/logo_goc")
    output_path: str | None = Field(
        default=None,
        description="Optional output video path. Default: outputs/<stem>_nologo.mp4",
    )
    max_workers: int = Field(
        default=2,
        ge=1,
        le=80,
        description="Frames processed in parallel per batch",
    )
    device: Literal["auto", "cuda", "mps", "cpu"] | None = Field(
        default=None,
        description="Optional compute device. Omit to keep current server device.",
    )
    crop_size: int = Field(
        default=INPAINT_CORNER_CROP_SIZE,
        ge=0,
        le=4096,
        description="Bottom-right crop size in px (0 = full frame).",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "video_path": "C:/Users/F6/Desktop/removeobjVideo/inputs/sample.mp4",
                    "mask_id": "1920x1080/veo_hd",
                    "max_workers": 2,
                }
            ]
        }
    }


class VideoTaskCreateResponse(BaseModel):
    task_id: str
    status: TaskStatus
    message: str = "Task queued"


class VideoTaskResult(BaseModel):
    output_path: str
    input_path: str
    mask_id: str
    width: int
    height: int
    fps: float
    frame_count: int
    elapsed_ms: int
    audio_preserved: bool
    device: str
    message: str = ""


class VideoTaskStatusResponse(BaseModel):
    task_id: str
    status: TaskStatus
    progress: float = Field(..., ge=0.0, le=1.0, description="0.0 → 1.0")
    message: str = ""
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    elapsed_ms: int | None = None
    error: str | None = None
    result: VideoTaskResult | None = None


class MaskInfo(BaseModel):
    id: str
    name: str
    width: int
    height: int
    created_at: str = ""


def _strip_data_url(value: str) -> str:
    text = (value or "").strip()
    if text.startswith("data:") and ";base64," in text:
        return text.split(";base64,", 1)[1]
    return text


def _decode_image_base64(image_base64: str) -> Image.Image:
    raw = _strip_data_url(image_base64)
    try:
        data = base64.b64decode(raw, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image_base64: {exc}") from exc
    if not data:
        raise HTTPException(status_code=400, detail="image_base64 is empty")
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {exc}") from exc


def _encode_image_base64(image: Image.Image, fmt: str) -> tuple[str, str]:
    fmt = fmt.lower()
    if fmt in ("jpg", "jpeg"):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=95, subsampling=0)
        return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/png"


def _apply_device(device: Literal["auto", "cuda", "mps", "cpu"] | None) -> None:
    if device is None:
        return
    try:
        set_device(device)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _resolve_video_path(video_path: str) -> Path:
    path = Path(video_path.strip().strip('"')).expanduser()
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Video not found: {path}")
    if path.suffix.lower() not in VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video extension: {path.suffix}. Allowed: {sorted(VIDEO_EXTS)}",
        )
    return path.resolve()


def _default_video_output(input_path: Path) -> Path:
    return OUTPUT_DIR / f"{input_path.stem}_nologo.mp4"


def _resolve_output_path(req_output: str | None, video_path: Path) -> Path:
    if req_output:
        output_path = Path(req_output.strip().strip('"')).expanduser()
        if not output_path.is_absolute():
            output_path = (ROOT_DIR / output_path).resolve()
        else:
            output_path = output_path.resolve()
        if output_path.suffix.lower() not in VIDEO_EXTS:
            output_path = output_path.with_suffix(".mp4")
    else:
        output_path = _default_video_output(video_path)

    if output_path.resolve() == video_path.resolve():
        raise HTTPException(
            status_code=400,
            detail="output_path must be different from video_path",
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _update_task(task_id: str, **fields: Any) -> None:
    with _tasks_lock:
        task = _tasks.get(task_id)
        if task is None:
            return
        task.update(fields)


def _get_task(task_id: str) -> dict[str, Any] | None:
    with _tasks_lock:
        task = _tasks.get(task_id)
        return dict(task) if task is not None else None


def _task_to_response(task: dict[str, Any]) -> VideoTaskStatusResponse:
    result = task.get("result")
    return VideoTaskStatusResponse(
        task_id=task["task_id"],
        status=task["status"],
        progress=float(task.get("progress", 0.0)),
        message=task.get("message") or "",
        created_at=float(task["created_at"]),
        started_at=task.get("started_at"),
        finished_at=task.get("finished_at"),
        elapsed_ms=task.get("elapsed_ms"),
        error=task.get("error"),
        result=VideoTaskResult(**result) if result else None,
    )


def _run_video_task(
    task_id: str,
    *,
    video_path: Path,
    output_path: Path,
    mask: np.ndarray,
    mask_id: str,
    max_workers: int,
    crop_size: int,
    device: Literal["auto", "cuda", "mps", "cpu"] | None,
    width: int,
    height: int,
    fps: float,
    frame_count: int,
) -> None:
    started = time.time()
    _update_task(
        task_id,
        status="running",
        started_at=started,
        progress=0.0,
        message="Starting...",
    )

    try:
        if device is not None:
            set_device(device)

        def on_progress(pct: float, message: str) -> None:
            _update_task(
                task_id,
                status="running",
                progress=float(np.clip(pct, 0.0, 0.99)),
                message=message,
            )

        result = process_video_fixed_mask(
            video_path,
            mask,
            output_path,
            max_workers=max_workers,
            crop_size=crop_size,
            progress_callback=on_progress,
        )
        elapsed_ms = int((time.time() - started) * 1000)
        _update_task(
            task_id,
            status="success",
            progress=1.0,
            message="Completed",
            finished_at=time.time(),
            elapsed_ms=elapsed_ms,
            error=None,
            result={
                "output_path": str(result.path),
                "input_path": str(video_path),
                "mask_id": mask_id,
                "width": width,
                "height": height,
                "fps": fps,
                "frame_count": frame_count,
                "elapsed_ms": elapsed_ms,
                "audio_preserved": result.audio_preserved,
                "device": str(get_device()),
                "message": result.message or "",
            },
        )
    except Exception as exc:
        elapsed_ms = int((time.time() - started) * 1000)
        _update_task(
            task_id,
            status="failed",
            progress=1.0,
            message="Failed",
            finished_at=time.time(),
            elapsed_ms=elapsed_ms,
            error=str(exc),
            result=None,
        )


@app.get("/health", summary="Health check")
def health():
    """```bash
curl http://127.0.0.1:8000/health
```"""
    with _tasks_lock:
        task_counts = {
            "queued": sum(1 for t in _tasks.values() if t["status"] == "queued"),
            "running": sum(1 for t in _tasks.values() if t["status"] == "running"),
            "success": sum(1 for t in _tasks.values() if t["status"] == "success"),
            "failed": sum(1 for t in _tasks.values() if t["status"] == "failed"),
        }
    return {
        "status": "ok",
        "device": str(get_device()),
        "device_label": device_label(),
        "available_devices": list_devices(),
        "default_video_workers": default_worker_count(get_device().type),
        "tasks": task_counts,
    }


@app.get("/v1/masks", response_model=list[MaskInfo], summary="List all masks")
def list_masks():
    """```bash
curl http://127.0.0.1:8000/v1/masks
```"""
    return [
        MaskInfo(
            id=t.id,
            name=t.name,
            width=t.width,
            height=t.height,
            created_at=t.created_at,
        )
        for t in list_all_templates()
    ]


@app.get("/v1/masks/{mask_id:path}", response_model=MaskInfo, summary="Get mask by id")
def get_mask(mask_id: str):
    """```bash
curl http://127.0.0.1:8000/v1/masks/1920x1080/veo_hd
```"""
    tpl = get_template_by_id(mask_id)
    if tpl is None:
        raise HTTPException(status_code=404, detail=f"Mask not found: {mask_id}")
    return MaskInfo(
        id=tpl.id,
        name=tpl.name,
        width=tpl.width,
        height=tpl.height,
        created_at=tpl.created_at,
    )


@app.post("/v1/inpaint", response_model=InpaintResponse, summary="Inpaint image")
def inpaint(req: InpaintRequest):
    """```bash
curl -X POST http://127.0.0.1:8000/v1/inpaint \\
  -H "Content-Type: application/json" \\
  -d '{"image_base64":"<BASE64>","mask_id":"1920x1080/veo_hd","output_format":"png"}'
```"""
    tpl = get_template_by_id(req.mask_id)
    if tpl is None:
        raise HTTPException(status_code=404, detail=f"Mask not found: {req.mask_id}")

    image = _decode_image_base64(req.image_base64)
    if image.size != (tpl.width, tpl.height):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Image size {image.width}x{image.height} does not match "
                f"mask size {tpl.width}x{tpl.height} (mask_id={tpl.id})"
            ),
        )

    try:
        mask = load_template(tpl.png_path, expected_size=image.size)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load mask: {exc}") from exc

    if int(np.count_nonzero(mask)) == 0:
        raise HTTPException(status_code=400, detail="Mask is empty")

    _apply_device(req.device)

    started = time.time()
    try:
        output = process_inpaint(np.array(image), mask, crop_size=req.crop_size)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inpaint failed: {exc}") from exc
    elapsed_ms = int((time.time() - started) * 1000)

    out_img = Image.fromarray(output).convert("RGB")
    b64, mime = _encode_image_base64(out_img, req.output_format)
    return InpaintResponse(
        image_base64=b64,
        width=out_img.width,
        height=out_img.height,
        mask_id=tpl.id,
        mime=mime,
        elapsed_ms=elapsed_ms,
        device=str(get_device()),
    )


@app.post(
    "/v1/inpaint/video",
    response_model=VideoTaskCreateResponse,
    summary="Submit video inpaint job (async)",
)
def inpaint_video(req: VideoInpaintRequest):
    """Validate input, create `task_id`, process in background.

```bash
curl -X POST http://127.0.0.1:8000/v1/inpaint/video \\
  -H "Content-Type: application/json" \\
  -d '{"video_path":"C:/path/to/video.mp4","mask_id":"1920x1080/veo_hd","max_workers":2}'
```

Then poll:
```bash
curl http://127.0.0.1:8000/v1/tasks/<TASK_ID>
```
"""
    tpl = get_template_by_id(req.mask_id)
    if tpl is None:
        raise HTTPException(status_code=404, detail=f"Mask not found: {req.mask_id}")

    video_path = _resolve_video_path(req.video_path)

    try:
        info = probe_video(video_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot read video: {exc}") from exc

    if (info.width, info.height) != (tpl.width, tpl.height):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Video size {info.width}x{info.height} does not match "
                f"mask size {tpl.width}x{tpl.height} (mask_id={tpl.id})"
            ),
        )

    try:
        mask = load_template(tpl.png_path, expected_size=(info.width, info.height))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load mask: {exc}") from exc

    if int(np.count_nonzero(mask)) == 0:
        raise HTTPException(status_code=400, detail="Mask is empty")

    output_path = _resolve_output_path(req.output_path, video_path)

    # Validate device early (fail fast before queueing)
    _apply_device(req.device)

    task_id = uuid.uuid4().hex
    now = time.time()
    with _tasks_lock:
        _tasks[task_id] = {
            "task_id": task_id,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "elapsed_ms": None,
            "error": None,
            "result": None,
        }

    worker = threading.Thread(
        target=_run_video_task,
        kwargs={
            "task_id": task_id,
            "video_path": video_path,
            "output_path": output_path,
            "mask": mask,
            "mask_id": tpl.id,
            "max_workers": req.max_workers,
            "crop_size": req.crop_size,
            "device": req.device,
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "frame_count": info.frame_count,
        },
        daemon=True,
        name=f"video-task-{task_id[:8]}",
    )
    worker.start()

    return VideoTaskCreateResponse(
        task_id=task_id,
        status="queued",
        message="Task queued. Poll GET /v1/tasks/{task_id}",
    )


@app.get(
    "/v1/tasks/{task_id}",
    response_model=VideoTaskStatusResponse,
    summary="Poll video task status",
)
def get_task(task_id: str):
    """```bash
curl http://127.0.0.1:8000/v1/tasks/<TASK_ID>
```

`status`: `queued` | `running` | `success` | `failed`
"""
    task = _get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
    return _task_to_response(task)


@app.get(
    "/v1/tasks",
    response_model=list[VideoTaskStatusResponse],
    summary="List recent video tasks",
)
def list_tasks():
    """```bash
curl http://127.0.0.1:8000/v1/tasks
```"""
    with _tasks_lock:
        tasks = sorted(_tasks.values(), key=lambda t: t["created_at"], reverse=True)
        snapshot = [dict(t) for t in tasks[:50]]
    return [_task_to_response(t) for t in snapshot]


# ═══════════════════════════════════════════════════════════════════════════════
# Web UI endpoints & static frontend
# ═══════════════════════════════════════════════════════════════════════════════

app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

DEFAULT_UI_SETTINGS: dict[str, Any] = {
    "device": None,
    "stroke_width": 30,
    "crop_enabled": True,
    "crop_size": INPAINT_CORNER_CROP_SIZE,
}


def _read_settings_file() -> dict[str, Any]:
    data = dict(DEFAULT_UI_SETTINGS)
    if SETTINGS_PATH.is_file():
        try:
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data.update({k: raw[k] for k in DEFAULT_UI_SETTINGS if k in raw})
        except Exception:
            pass
    return data


def _write_settings_file(data: dict[str, Any]) -> None:
    SETTINGS_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _decode_mask_base64(mask_base64: str, expected_size: tuple[int, int]) -> np.ndarray:
    """Decode a PNG/data-URL mask (alpha or grayscale > 0) to 2D uint8 (0/255)."""
    raw = _strip_data_url(mask_base64)
    try:
        data = base64.b64decode(raw, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid mask_base64: {exc}") from exc
    if not data:
        raise HTTPException(status_code=400, detail="mask_base64 is empty")
    try:
        img = Image.open(io.BytesIO(data))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot decode mask: {exc}") from exc
    if img.size != expected_size:
        img = img.resize(expected_size, Image.Resampling.NEAREST)
    arr = np.array(img)
    if arr.ndim == 3:
        channel = arr[:, :, 3] if arr.shape[2] == 4 else arr[:, :, 0]
    else:
        channel = arr
    return np.where(channel > 0, 255, 0).astype(np.uint8)


def _resolve_ui_mask(
    expected_size: tuple[int, int],
    mask_id: str | None,
    mask_base64: str | None,
) -> tuple[np.ndarray, str]:
    if mask_base64:
        mask = _decode_mask_base64(mask_base64, expected_size)
        if int(np.count_nonzero(mask)) == 0:
            raise HTTPException(status_code=400, detail="Mask is empty")
        return mask, "Vẽ tay"
    if mask_id:
        tpl = get_template_by_id(mask_id)
        if tpl is None:
            raise HTTPException(status_code=404, detail=f"Mask not found: {mask_id}")
        if (tpl.width, tpl.height) != expected_size:
            raise HTTPException(
                status_code=400,
                detail=f"Mask {tpl.id} ({tpl.width}x{tpl.height}) != media {expected_size[0]}x{expected_size[1]}",
            )
        mask = load_template(tpl.png_path, expected_size=expected_size)
        if int(np.count_nonzero(mask)) == 0:
            raise HTTPException(status_code=400, detail="Mask is empty")
        return mask, tpl.name
    raise HTTPException(status_code=400, detail="Provide either mask_id or mask_base64")


class SettingsUpdateRequest(BaseModel):
    device: Literal["cuda", "mps", "cpu"] | None = None
    stroke_width: int | None = Field(default=None, ge=1, le=100)
    crop_enabled: bool | None = None
    crop_size: int | None = Field(default=None, ge=64, le=4096)


class VideoProbeRequest(BaseModel):
    video_path: str


class UIImageInpaintRequest(BaseModel):
    image_base64: str
    mask_id: str | None = None
    mask_base64: str | None = None
    output_format: Literal["png", "jpg", "jpeg"] = "png"
    crop_size: int = Field(default=INPAINT_CORNER_CROP_SIZE, ge=0, le=4096)


class UIVideoInpaintRequest(BaseModel):
    video_path: str
    mask_id: str | None = None
    mask_base64: str | None = None
    max_workers: int = Field(default=2, ge=1, le=80)
    crop_size: int = Field(default=INPAINT_CORNER_CROP_SIZE, ge=0, le=4096)


class CreateMaskRequest(BaseModel):
    name: str
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    mask_base64: str


class RenameMaskRequest(BaseModel):
    name: str


@app.get("/", include_in_schema=False)
def serve_web_ui():
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Web UI not found")
    return FileResponse(index_path)


@app.get("/api/settings", include_in_schema=False)
def api_get_settings():
    saved = _read_settings_file()
    saved_dev = saved.get("device")
    if isinstance(saved_dev, str) and saved_dev in list_devices():
        try:
            set_device(saved_dev)
        except Exception:
            pass
    devices = []
    for name in list_devices():
        if name == "cuda":
            import torch

            label = f"GPU — {torch.cuda.get_device_name(0)}"
        elif name == "mps":
            label = "GPU — Apple MPS"
        else:
            label = "CPU"
        devices.append({"id": name, "label": label})
    return {
        "device": get_device().type,
        "device_label": device_label(),
        "available_devices": devices,
        "stroke_width": int(saved.get("stroke_width", 30)),
        "crop_enabled": bool(saved.get("crop_enabled", True)),
        "crop_size": int(saved.get("crop_size", INPAINT_CORNER_CROP_SIZE)),
        "default_workers": default_worker_count(get_device().type),
    }


@app.post("/api/settings", include_in_schema=False)
def api_update_settings(req: SettingsUpdateRequest):
    current = _read_settings_file()
    if req.device is not None:
        _apply_device(req.device)
        current["device"] = req.device
    if req.stroke_width is not None:
        current["stroke_width"] = int(req.stroke_width)
    if req.crop_enabled is not None:
        current["crop_enabled"] = bool(req.crop_enabled)
    if req.crop_size is not None:
        current["crop_size"] = int(req.crop_size)
    _write_settings_file(current)
    return api_get_settings()


@app.post("/api/pick-video", include_in_schema=False)
def api_pick_video():
    if sys.platform == "darwin":
        initial = str(INPUTS_DIR if INPUTS_DIR.is_dir() else Path.home()).replace('"', '\\"')
        script = (
            f'POSIX path of (choose file with prompt "Chọn video" '
            f'default location (POSIX file "{initial}"))'
        )
        try:
            proc = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return {"path": proc.stdout.strip()}
        except Exception:
            pass
        return {"path": None}
    return {"path": None}


@app.post("/api/video/probe", include_in_schema=False)
def api_probe_video(req: VideoProbeRequest):
    path = _resolve_video_path(req.video_path)
    try:
        info = probe_video(path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot read video: {exc}") from exc
    return {
        "video_path": str(path),
        "name": path.name,
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "frame_count": info.frame_count,
        "duration_sec": info.duration_sec,
        "size_bytes": path.stat().st_size,
        "default_workers": default_worker_count(get_device().type),
    }


@app.get("/api/video/frame", include_in_schema=False)
def api_get_video_frame(
    video_path: str = Query(...),
    frame_idx: int = Query(0, ge=0),
):
    path = _resolve_video_path(video_path)
    try:
        frame_rgb = extract_frame(path, frame_idx)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot extract frame: {exc}") from exc
    buf = io.BytesIO()
    Image.fromarray(frame_rgb).save(buf, format="JPEG", quality=90)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


@app.post("/api/image/inpaint", include_in_schema=False)
def api_ui_image_inpaint(req: UIImageInpaintRequest):
    image = _decode_image_base64(req.image_base64)
    mask, mask_source = _resolve_ui_mask(image.size, req.mask_id, req.mask_base64)
    started = time.time()
    try:
        output = process_inpaint(np.array(image), mask, crop_size=req.crop_size)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inpaint failed: {exc}") from exc
    elapsed_ms = int((time.time() - started) * 1000)
    out_img = Image.fromarray(output).convert("RGB")
    b64, mime = _encode_image_base64(out_img, req.output_format)
    return {
        "image_base64": b64,
        "mime": mime,
        "width": out_img.width,
        "height": out_img.height,
        "elapsed_ms": elapsed_ms,
        "mask_source": mask_source,
        "device": str(get_device()),
    }


@app.post("/api/video/inpaint", include_in_schema=False)
def api_ui_video_inpaint(req: UIVideoInpaintRequest):
    video_path = _resolve_video_path(req.video_path)
    try:
        info = probe_video(video_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot read video: {exc}") from exc
    mask, mask_source = _resolve_ui_mask(
        (info.width, info.height), req.mask_id, req.mask_base64
    )
    output_path = _default_video_output(video_path)
    task_id = uuid.uuid4().hex
    now = time.time()
    with _tasks_lock:
        _tasks[task_id] = {
            "task_id": task_id,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "elapsed_ms": None,
            "error": None,
            "result": None,
        }
    worker = threading.Thread(
        target=_run_video_task,
        kwargs={
            "task_id": task_id,
            "video_path": video_path,
            "output_path": output_path,
            "mask": mask,
            "mask_id": req.mask_id or mask_source,
            "max_workers": req.max_workers,
            "crop_size": req.crop_size,
            "device": None,
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "frame_count": info.frame_count,
        },
        daemon=True,
        name=f"video-task-{task_id[:8]}",
    )
    worker.start()
    return {"task_id": task_id, "status": "queued", "mask_source": mask_source}


@app.get("/api/masks", include_in_schema=False)
def api_ui_list_masks(
    width: int | None = Query(default=None),
    height: int | None = Query(default=None),
):
    items = []
    for tpl in list_all_templates():
        mask_arr = load_template(tpl.png_path, expected_size=(tpl.width, tpl.height))
        thumb = preview_thumbnail(mask_arr, max_side=140)
        buf = io.BytesIO()
        thumb.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        compatible = (
            width is None
            or height is None
            or (tpl.width == width and tpl.height == height)
        )
        items.append(
            {
                "id": tpl.id,
                "name": tpl.name,
                "width": tpl.width,
                "height": tpl.height,
                "created_at": tpl.created_at,
                "compatible": compatible,
                "thumbnail": f"data:image/png;base64,{b64}",
            }
        )
    items.sort(key=lambda x: (not x["compatible"], x["name"].lower()))
    return items


@app.post("/api/masks", include_in_schema=False)
def api_ui_create_mask(req: CreateMaskRequest):
    mask = _decode_mask_base64(req.mask_base64, (req.width, req.height))
    if int(np.count_nonzero(mask)) == 0:
        raise HTTPException(status_code=400, detail="Mask is empty")
    try:
        tpl = save_template(req.name, mask)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "id": tpl.id,
        "name": tpl.name,
        "width": tpl.width,
        "height": tpl.height,
    }


@app.patch("/api/masks/{mask_id:path}", include_in_schema=False)
def api_ui_rename_mask(mask_id: str, req: RenameMaskRequest):
    tpl = get_template_by_id(mask_id)
    if tpl is None:
        raise HTTPException(status_code=404, detail=f"Mask not found: {mask_id}")
    try:
        updated = rename_template(tpl.png_path, req.name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": updated.id, "name": updated.name}


@app.delete("/api/masks/{mask_id:path}", include_in_schema=False)
def api_ui_delete_mask(mask_id: str):
    tpl = get_template_by_id(mask_id)
    if tpl is None:
        raise HTTPException(status_code=404, detail=f"Mask not found: {mask_id}")
    delete_template(tpl.png_path)
    return {"deleted": mask_id}


@app.get("/api/files", include_in_schema=False)
def api_serve_output_file(path: str = Query(...), download: bool = Query(False)):
    target = Path(path).resolve()
    out_root = OUTPUT_DIR.resolve()
    if out_root not in target.parents and target != out_root:
        raise HTTPException(status_code=403, detail="Access denied")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if download:
        return FileResponse(target, filename=target.name)
    return FileResponse(target)


@app.post("/api/shutdown", include_in_schema=False)
def api_shutdown():
    pid = os.getpid()
    subprocess.Popen(
        ["bash", "-c", f"sleep 0.5; kill -TERM {pid}"],
        start_new_session=True,
    )
    return {"status": "shutting_down"}
