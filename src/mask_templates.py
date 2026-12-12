"""Persist and load binary mask templates grouped by image size (WxH)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

TEMPLATES_ROOT = Path(__file__).resolve().parent.parent / "mask_templates"


@dataclass(frozen=True)
class MaskTemplate:
    name: str
    width: int
    height: int
    png_path: Path
    json_path: Path
    created_at: str

    @property
    def id(self) -> str:
        return f"{self.width}x{self.height}/{self.png_path.stem}"

    @property
    def size_label(self) -> str:
        return f"{self.width}×{self.height}"


def size_dir(width: int, height: int) -> Path:
    return TEMPLATES_ROOT / f"{width}x{height}"


def parse_size_folder(name: str) -> tuple[int, int] | None:
    """Parse folder name like '1920x1080' -> (1920, 1080)."""
    m = re.fullmatch(r"(\d+)x(\d+)", name.strip().lower())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _slugify(name: str) -> str:
    slug = name.strip().lower()
    slug = re.sub(r"\s+", "_", slug)
    slug = re.sub(r"[^a-z0-9_\-]+", "", slug)
    slug = slug.strip("_-")
    return slug or "mask"


def _unique_stem(folder: Path, stem: str) -> str:
    candidate = stem
    n = 2
    while (folder / f"{candidate}.png").exists():
        candidate = f"{stem}_{n}"
        n += 1
    return candidate


def list_templates(width: int, height: int) -> list[MaskTemplate]:
    folder = size_dir(width, height)
    if not folder.is_dir():
        return []

    templates: list[MaskTemplate] = []
    for png_path in sorted(folder.glob("*.png")):
        json_path = png_path.with_suffix(".json")
        name = png_path.stem
        created_at = ""
        if json_path.is_file():
            try:
                meta = json.loads(json_path.read_text(encoding="utf-8"))
                name = meta.get("name") or name
                created_at = meta.get("created_at") or ""
            except (json.JSONDecodeError, OSError):
                pass
        templates.append(
            MaskTemplate(
                name=name,
                width=width,
                height=height,
                png_path=png_path,
                json_path=json_path,
                created_at=created_at,
            )
        )
    return templates


def list_size_groups() -> list[tuple[int, int, list[MaskTemplate]]]:
    """All mask groups as (width, height, templates), current-relevant sizes first by area desc."""
    if not TEMPLATES_ROOT.is_dir():
        return []

    groups: list[tuple[int, int, list[MaskTemplate]]] = []
    for folder in sorted(TEMPLATES_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        parsed = parse_size_folder(folder.name)
        if parsed is None:
            continue
        width, height = parsed
        templates = list_templates(width, height)
        if templates:
            groups.append((width, height, templates))

    groups.sort(key=lambda g: (-g[0] * g[1], -g[0], -g[1]))
    return groups


def list_all_templates() -> list[MaskTemplate]:
    templates: list[MaskTemplate] = []
    for _w, _h, group in list_size_groups():
        templates.extend(group)
    return templates


def get_template_by_id(mask_id: str) -> MaskTemplate | None:
    """Resolve mask id like '1920x1080/logo_goc' to a MaskTemplate."""
    raw = (mask_id or "").strip().replace("\\", "/")
    if not raw or "/" not in raw:
        return None
    size_part, stem = raw.split("/", 1)
    parsed = parse_size_folder(size_part)
    if parsed is None or not stem:
        return None
    width, height = parsed
    # Prevent path traversal
    stem = Path(stem).name
    if not stem:
        return None
    for tpl in list_templates(width, height):
        if tpl.png_path.stem == stem or tpl.id == f"{width}x{height}/{stem}":
            return tpl
    # Fallback: file exists even without json
    png_path = size_dir(width, height) / f"{stem}.png"
    if png_path.is_file():
        return MaskTemplate(
            name=stem,
            width=width,
            height=height,
            png_path=png_path,
            json_path=png_path.with_suffix(".json"),
            created_at="",
        )
    return None


def save_template(name: str, mask: np.ndarray) -> MaskTemplate:
    """Save a binary mask (H,W), values >0 = remove region."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")

    height, width = mask.shape
    folder = size_dir(width, height)
    folder.mkdir(parents=True, exist_ok=True)

    stem = _unique_stem(folder, _slugify(name))
    png_path = folder / f"{stem}.png"
    json_path = folder / f"{stem}.json"

    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    Image.fromarray(binary).save(png_path, format="PNG", compress_level=1)

    created_at = datetime.now(timezone.utc).isoformat()
    meta = {
        "name": name.strip() or stem,
        "width": width,
        "height": height,
        "created_at": created_at,
    }
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return MaskTemplate(
        name=meta["name"],
        width=width,
        height=height,
        png_path=png_path,
        json_path=json_path,
        created_at=created_at,
    )


def load_template(png_path: str | Path, expected_size: tuple[int, int] | None = None) -> np.ndarray:
    """Load mask as uint8 HxW (255 = remove)."""
    path = Path(png_path)
    img = Image.open(path).convert("L")
    if expected_size is not None and img.size != expected_size:
        raise ValueError(
            f"Mask size {img.size} does not match image size {expected_size}"
        )
    arr = np.array(img)
    return np.where(arr > 0, 255, 0).astype(np.uint8)


def delete_template(png_path: str | Path) -> None:
    path = Path(png_path)
    json_path = path.with_suffix(".json")
    if path.is_file():
        path.unlink()
    if json_path.is_file():
        json_path.unlink()


def rename_template(png_path: str | Path, new_name: str) -> MaskTemplate:
    """Update display name in metadata JSON (file stem / id stays the same)."""
    path = Path(png_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mask không tồn tại: {path}")

    name = (new_name or "").strip()
    if not name:
        raise ValueError("Tên mask không được để trống")

    # Infer size from parent folder 1920x1080
    parsed = parse_size_folder(path.parent.name)
    if parsed is None:
        raise ValueError(f"Thư mục mask không hợp lệ: {path.parent.name}")
    width, height = parsed

    json_path = path.with_suffix(".json")
    meta: dict = {}
    if json_path.is_file():
        try:
            meta = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            meta = {}

    meta["name"] = name
    meta["width"] = width
    meta["height"] = height
    if not meta.get("created_at"):
        meta["created_at"] = datetime.now(timezone.utc).isoformat()
    meta["updated_at"] = datetime.now(timezone.utc).isoformat()

    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return MaskTemplate(
        name=name,
        width=width,
        height=height,
        png_path=path,
        json_path=json_path,
        created_at=str(meta.get("created_at") or ""),
    )


def preview_thumbnail(mask: np.ndarray, max_side: int = 160) -> Image.Image:
    """Small magenta-on-dark preview of a binary mask."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")
    h, w = mask.shape
    scale = min(1.0, max_side / max(h, w))
    pw, ph = max(1, int(w * scale)), max(1, int(h * scale))
    small = Image.fromarray(np.where(mask > 0, 255, 0).astype(np.uint8)).resize(
        (pw, ph), Image.NEAREST
    )
    alpha = np.array(small)
    rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
    rgba[:, :, 0] = 255
    rgba[:, :, 2] = 255
    rgba[:, :, 3] = np.where(alpha > 0, 220, 40)
    # dark background where not masked
    bg = np.zeros((ph, pw, 4), dtype=np.uint8)
    bg[:, :, 3] = 255
    bg[:, :, 0] = 40
    bg[:, :, 1] = 40
    bg[:, :, 2] = 40
    out = bg.copy()
    painted = alpha > 0
    out[painted] = rgba[painted]
    return Image.fromarray(out)
