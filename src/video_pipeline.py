"""Fixed-mask video logo removal with bounded concurrent frame processing."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from src.core import INPAINT_CORNER_CROP_SIZE, process_inpaint

ProgressCallback = Callable[[float, str], None]


def _safe_print(msg: str) -> None:
    """Windows consoles (cp1252) can't print Vietnamese; never crash on log."""
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode("ascii"), flush=True)


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height


def probe_video(path: str | Path) -> VideoInfo:
    path = str(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Không mở được video: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    if width <= 0 or height <= 0:
        raise ValueError("Video không có kích thước hợp lệ")
    if fps <= 1e-3:
        fps = 25.0
    if frame_count <= 0:
        # Fallback: count by reading (rare for broken metadata)
        frame_count = _count_frames(path)

    duration_sec = frame_count / fps if fps > 0 else 0.0
    return VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration_sec,
    )


def _count_frames(path: str) -> int:
    cap = cv2.VideoCapture(path)
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    return n


def extract_frame(path: str | Path, frame_index: int) -> np.ndarray:
    """Return one RGB frame (HxWx3 uint8)."""
    path = str(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Không mở được video: {path}")

    frame_index = max(0, int(frame_index))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, bgr = cap.read()
    # Some containers seek poorly — fall back to sequential read
    if not ok:
        cap.release()
        cap = cv2.VideoCapture(path)
        bgr = None
        for i in range(frame_index + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if i == frame_index:
                bgr = frame
    cap.release()

    if bgr is None:
        raise ValueError(f"Không đọc được frame {frame_index}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _ffmpeg_exe() -> str | None:
    """System ffmpeg, or the binary bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _source_has_audio(ffmpeg: str, source_video: Path) -> bool:
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(source_video)],
        capture_output=True,
        text=True,
        check=False,
    )
    # ffmpeg prints stream info to stderr even on "success" (no output file)
    return "Audio:" in (result.stderr or "")


def _run_ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _export_final_mp4(
    silent_video: Path, source_video: Path, output_path: Path
) -> tuple[bool, str]:
    """Encode browser-playable H.264 MP4 and mux audio from the source when present.

    OpenCV usually writes ``mp4v`` which browsers cannot preview in ``st.video``.
    Always re-encode video with libx264 + yuv420p + faststart.
    """
    ffmpeg = _ffmpeg_exe()
    if not ffmpeg:
        shutil.copy2(silent_video, output_path)
        return False, (
            "Không tìm thấy ffmpeg. Preview trình duyệt có thể không chạy "
            "(codec mp4v). Cài `imageio-ffmpeg` để xuất H.264 + giữ audio."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    has_audio = _source_has_audio(ffmpeg, source_video)

    # Common H.264 settings that work in Chrome/Edge/Safari + Streamlit preview
    video_args = [
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
    ]

    if has_audio:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(silent_video),
            "-i",
            str(source_video),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *video_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_path),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(silent_video),
            "-map",
            "0:v:0",
            *video_args,
            "-an",
            str(output_path),
        ]

    if output_path.exists():
        output_path.unlink(missing_ok=True)

    result = _run_ffmpeg(cmd)
    if result.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
        if has_audio and not _source_has_audio(ffmpeg, output_path):
            err = (result.stderr or "").strip()[-800:]
            return False, f"Xuất H.264 xong nhưng mất audio.\n{err}"
        if has_audio:
            return True, "Đã xuất H.264 (preview được) và ghép audio."
        return True, "Đã xuất H.264 (video nguồn không có audio)."

    err = (result.stderr or result.stdout or "").strip()[-1200:]
    shutil.copy2(silent_video, output_path)
    return False, f"Xuất H.264 thất bại, giữ file tạm mp4v.\n{err}"


def _open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    w, h = size
    # Intermediate file only — final export re-encodes to H.264 via ffmpeg.
    for fourcc_name in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError("Không tạo được VideoWriter (thử mp4v/avc1/XVID)")


@dataclass(frozen=True)
class VideoProcessResult:
    path: Path
    audio_preserved: bool
    message: str = ""


def process_video_fixed_mask(
    input_path: str | Path,
    mask: np.ndarray,
    output_path: str | Path,
    max_workers: int = 2,
    crop_size: int = INPAINT_CORNER_CROP_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> VideoProcessResult:
    """Inpaint every frame with the same mask.

    Processes frames in windows of ``max_workers`` (bounded concurrency) so GPU/CPU
    are kept busy without loading / scheduling the entire video at once.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    info = probe_video(input_path)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")
    if mask.shape != (info.height, info.width):
        raise ValueError(
            f"Mask size {mask.shape[::-1]} does not match video {info.width}x{info.height}"
        )
    if int(np.count_nonzero(mask)) == 0:
        raise ValueError("Mask rỗng")

    max_workers = max(1, min(int(max_workers), 80))
    # Shared read-only mask for worker threads
    mask_shared = np.ascontiguousarray(mask)

    def report(pct: float, msg: str) -> None:
        if progress_callback:
            progress_callback(float(np.clip(pct, 0.0, 1.0)), msg)

    report(0.0, "Đang mở video...")
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Không mở được video: {input_path}")

    audio_preserved = False
    mux_msg = ""

    with tempfile.TemporaryDirectory(prefix="removeobj_vid_") as tmpdir:
        silent_path = Path(tmpdir) / "silent.mp4"
        writer = _open_writer(silent_path, info.fps, (info.width, info.height))

        done = 0
        total = max(info.frame_count, 1)
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                while True:
                    batch_rgb: list[np.ndarray] = []
                    for _ in range(max_workers):
                        ok, bgr = cap.read()
                        if not ok:
                            break
                        batch_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    if not batch_rgb:
                        break

                    # Bounded window: only max_workers frames in flight
                    futures = {
                        pool.submit(process_inpaint, frame, mask_shared, crop_size=crop_size): idx
                        for idx, frame in enumerate(batch_rgb)
                    }
                    results: list[np.ndarray | None] = [None] * len(batch_rgb)
                    for fut in as_completed(futures):
                        idx = futures[fut]
                        results[idx] = fut.result()

                    for out_rgb in results:
                        assert out_rgb is not None
                        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
                        if out_bgr.shape[1] != info.width or out_bgr.shape[0] != info.height:
                            out_bgr = cv2.resize(
                                out_bgr,
                                (info.width, info.height),
                                interpolation=cv2.INTER_LINEAR,
                            )
                        writer.write(out_bgr)
                        done += 1
                        report(
                            done / total,
                            f"Đã xử lý {done}/{info.frame_count} frame (song song ×{max_workers})",
                        )
        finally:
            writer.release()
            cap.release()

        report(0.98, "Đang xuất H.264 + ghép audio...")
        muxed, mux_msg = _export_final_mp4(silent_path, input_path, output_path)
        if muxed:
            audio_preserved = True
            _safe_print(mux_msg)
        else:
            # _export_final_mp4 already copied silent fallback when encode failed
            audio_preserved = False
            _safe_print(f"Final export issue: {mux_msg}")

    report(1.0, "Hoàn tất!")
    return VideoProcessResult(
        path=output_path,
        audio_preserved=audio_preserved,
        message=mux_msg,
    )


def default_worker_count(device_type: str = "cpu") -> int:
    """Sensible default concurrency: small on GPU (VRAM), a bit higher on CPU."""
    if device_type in ("cuda", "mps"):
        return 2
    return 2
