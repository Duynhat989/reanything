import base64
import json
import os
import re
import time
import uuid
from io import BytesIO
from pathlib import Path
import cv2   

# For inpainting

import numpy as np
import pandas as pd
from PIL import Image


import argparse
import io
import multiprocessing
import threading
from typing import Union

import torch

# Serialize model forward: CUDA/MPS + shared JIT model are not safe for
# overlapping concurrent inferences. CPU prep outside this lock can still overlap.
_INFER_LOCK = threading.Lock()

try:
    torch._C._jit_override_can_fuse_on_cpu(False)
    torch._C._jit_override_can_fuse_on_gpu(False)
    torch._C._jit_set_texpr_fuser_enabled(False)
    torch._C._jit_set_nvfuser_enabled(False)
except:
    pass

from src.helper import (
    download_model,
    load_img,
    norm_img,
    numpy_to_bytes,
    pad_img_to_modulo,
    resize_max_size,
)

NUM_THREADS = str(multiprocessing.cpu_count())

os.environ["OMP_NUM_THREADS"] = NUM_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = NUM_THREADS
os.environ["MKL_NUM_THREADS"] = NUM_THREADS
os.environ["VECLIB_MAXIMUM_THREADS"] = NUM_THREADS
os.environ["NUMEXPR_NUM_THREADS"] = NUM_THREADS
if os.environ.get("CACHE_DIR"):
    os.environ["TORCH_HOME"] = os.environ["CACHE_DIR"]

#BUILD_DIR = os.environ.get("LAMA_CLEANER_BUILD_DIR", "./lama_cleaner/app/build")

# For Seam-carving

from scipy import ndimage as ndi

SEAM_COLOR = np.array([255, 200, 200])    # seam visualization color (BGR)
SHOULD_DOWNSIZE = True                    # if True, downsize image for faster carving
DOWNSIZE_WIDTH = 500                      # resized image width if SHOULD_DOWNSIZE is True
ENERGY_MASK_CONST = 100000.0              # large energy value for protective masking
MASK_THRESHOLD = 10                       # minimum pixel intensity for binary mask
USE_FORWARD_ENERGY = True                 # if True, use forward energy algorithm

def list_devices() -> list[str]:
    """Return selectable device names, preferred first."""
    devices: list[str] = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        devices.append("mps")
    devices.append("cpu")
    return devices


def _resolve_device(name: str | None = None) -> torch.device:
    """Resolve a device name. Use INPAINT_DEVICE env, or 'auto'."""
    preferred = (name or os.environ.get("INPAINT_DEVICE") or "auto").strip().lower()
    available = list_devices()

    if preferred in ("auto", ""):
        return torch.device(available[0])
    if preferred.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA không khả dụng trên máy này")
        return torch.device(preferred if ":" in preferred else "cuda")
    if preferred == "mps":
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise RuntimeError("MPS không khả dụng trên máy này")
        return torch.device("mps")
    if preferred == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Device không hợp lệ: {name!r}. Chọn một trong: {available + ['auto']}")


def device_label(dev: torch.device | None = None) -> str:
    d = dev or device
    if d.type == "cuda":
        try:
            return f"GPU ({torch.cuda.get_device_name(d.index or 0)})"
        except Exception:
            return "GPU (CUDA)"
    if d.type == "mps":
        return "GPU (Apple MPS)"
    return "CPU"


device = _resolve_device()
model_path = "./assets/big-lama.pt"
model = torch.jit.load(model_path, map_location=device)
model = model.to(device)
model.eval()
print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))


def get_device() -> torch.device:
    return device


def set_device(name: str) -> torch.device:
    """Move the inpainting model to the requested device and return it."""
    global device, model
    new_device = _resolve_device(name)
    if new_device == device:
        return device
    model = model.to(new_device)
    device = new_device
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Switched device: {device_label(device)}")
    return device


########################################
# UTILITY CODE
########################################


def visualize(im, boolmask=None, rotate=False):
    vis = im.astype(np.uint8)
    if boolmask is not None:
        vis[np.where(boolmask == False)] = SEAM_COLOR
    if rotate:
        vis = rotate_image(vis, False)
    cv2.imshow("visualization", vis)
    cv2.waitKey(1)
    return vis

def resize(image, width):
    dim = None
    h, w = image.shape[:2]
    dim = (width, int(h * width / float(w)))
    image = image.astype('float32')
    return cv2.resize(image, dim)

def rotate_image(image, clockwise):
    k = 1 if clockwise else 3
    return np.rot90(image, k)    


########################################
# ENERGY FUNCTIONS
########################################

def backward_energy(im):
    """
    Simple gradient magnitude energy map.
    """
    xgrad = ndi.convolve1d(im, np.array([1, 0, -1]), axis=1, mode='wrap')
    ygrad = ndi.convolve1d(im, np.array([1, 0, -1]), axis=0, mode='wrap')
    
    grad_mag = np.sqrt(np.sum(xgrad**2, axis=2) + np.sum(ygrad**2, axis=2))

    # vis = visualize(grad_mag)
    # cv2.imwrite("backward_energy_demo.jpg", vis)

    return grad_mag

def forward_energy(im):
    """
    Forward energy algorithm as described in "Improved Seam Carving for Video Retargeting".
    """
    h, w = im.shape[:2]
    im = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64)

    energy = np.zeros((h, w))
    m = np.zeros((h, w))
    
    U = np.roll(im, 1, axis=0)
    L = np.roll(im, 1, axis=1)
    R = np.roll(im, -1, axis=1)
    
    cU = np.abs(R - L)
    cL = np.abs(U - L) + cU
    cR = np.abs(U - R) + cU
    
    for i in range(1, h):
        mU = m[i-1]
        mL = np.roll(mU, 1)
        mR = np.roll(mU, -1)
        
        mULR = np.array([mU, mL, mR])
        cULR = np.array([cU[i], cL[i], cR[i]])
        mULR += cULR

        argmins = np.argmin(mULR, axis=0)
        m[i] = np.choose(argmins, mULR)
        energy[i] = np.choose(argmins, cULR)
    
    # vis = visualize(energy)
    # cv2.imwrite("forward_energy_demo.jpg", vis)     
        
    return energy

########################################
# SEAM HELPER FUNCTIONS
######################################## 

def add_seam(im, seam_idx):
    """
    Add a vertical seam to a 3-channel color image at the indices provided 
    by averaging the pixels values to the left and right of the seam.
    """
    h, w = im.shape[:2]
    output = np.zeros((h, w + 1, 3))
    for row in range(h):
        col = seam_idx[row]
        for ch in range(3):
            if col == 0:
                p = np.mean(im[row, col: col + 2, ch])
                output[row, col, ch] = im[row, col, ch]
                output[row, col + 1, ch] = p
                output[row, col + 1:, ch] = im[row, col:, ch]
            else:
                p = np.mean(im[row, col - 1: col + 1, ch])
                output[row, : col, ch] = im[row, : col, ch]
                output[row, col, ch] = p
                output[row, col + 1:, ch] = im[row, col:, ch]

    return output

def add_seam_grayscale(im, seam_idx):
    """
    Add a vertical seam to a grayscale image at the indices provided 
    by averaging the pixels values to the left and right of the seam.
    """    
    h, w = im.shape[:2]
    output = np.zeros((h, w + 1))
    for row in range(h):
        col = seam_idx[row]
        if col == 0:
            p = np.mean(im[row, col: col + 2])
            output[row, col] = im[row, col]
            output[row, col + 1] = p
            output[row, col + 1:] = im[row, col:]
        else:
            p = np.mean(im[row, col - 1: col + 1])
            output[row, : col] = im[row, : col]
            output[row, col] = p
            output[row, col + 1:] = im[row, col:]

    return output

def remove_seam(im, boolmask):
    h, w = im.shape[:2]
    boolmask3c = np.stack([boolmask] * 3, axis=2)
    return im[boolmask3c].reshape((h, w - 1, 3))

def remove_seam_grayscale(im, boolmask):
    h, w = im.shape[:2]
    return im[boolmask].reshape((h, w - 1))

def get_minimum_seam(im, mask=None, remove_mask=None):
    """
    DP algorithm for finding the seam of minimum energy.
    """
    h, w = im.shape[:2]
    energyfn = forward_energy if USE_FORWARD_ENERGY else backward_energy
    M = energyfn(im)

    if mask is not None:
        M[np.where(mask > MASK_THRESHOLD)] = ENERGY_MASK_CONST

    # give removal mask priority over protective mask by using larger negative value
    if remove_mask is not None:
        M[np.where(remove_mask > MASK_THRESHOLD)] = -ENERGY_MASK_CONST * 100

    seam_idx, boolmask = compute_shortest_path(M, im, h, w)

    return np.array(seam_idx), boolmask

def compute_shortest_path(M, im, h, w):
    backtrack = np.zeros_like(M, dtype=np.int_)


    # populate DP matrix
    for i in range(1, h):
        for j in range(0, w):
            if j == 0:
                idx = np.argmin(M[i - 1, j:j + 2])
                backtrack[i, j] = idx + j
                min_energy = M[i-1, idx + j]
            else:
                idx = np.argmin(M[i - 1, j - 1:j + 2])
                backtrack[i, j] = idx + j - 1
                min_energy = M[i - 1, idx + j - 1]

            M[i, j] += min_energy

    # backtrack to find path
    seam_idx = []
    boolmask = np.ones((h, w), dtype=np.bool_)
    j = np.argmin(M[-1])
    for i in range(h-1, -1, -1):
        boolmask[i, j] = False
        seam_idx.append(j)
        j = backtrack[i, j]

    seam_idx.reverse()
    return seam_idx, boolmask

########################################
# MAIN ALGORITHM
######################################## 

def seams_removal(im, num_remove, mask=None, vis=False, rot=False):
    for _ in range(num_remove):
        seam_idx, boolmask = get_minimum_seam(im, mask)
        if vis:
            visualize(im, boolmask, rotate=rot)
        im = remove_seam(im, boolmask)
        if mask is not None:
            mask = remove_seam_grayscale(mask, boolmask)
    return im, mask


def seams_insertion(im, num_add, mask=None, vis=False, rot=False):
    seams_record = []
    temp_im = im.copy()
    temp_mask = mask.copy() if mask is not None else None

    for _ in range(num_add):
        seam_idx, boolmask = get_minimum_seam(temp_im, temp_mask)
        if vis:
            visualize(temp_im, boolmask, rotate=rot)

        seams_record.append(seam_idx)
        temp_im = remove_seam(temp_im, boolmask)
        if temp_mask is not None:
            temp_mask = remove_seam_grayscale(temp_mask, boolmask)

    seams_record.reverse()

    for _ in range(num_add):
        seam = seams_record.pop()
        im = add_seam(im, seam)
        if vis:
            visualize(im, rotate=rot)
        if mask is not None:
            mask = add_seam_grayscale(mask, seam)

        # update the remaining seam indices
        for remaining_seam in seams_record:
            remaining_seam[np.where(remaining_seam >= seam)] += 2         

    return im, mask

########################################
# MAIN DRIVER FUNCTIONS
########################################

def seam_carve(im, dy, dx, mask=None, vis=False):
    im = im.astype(np.float64)
    h, w = im.shape[:2]
    assert h + dy > 0 and w + dx > 0 and dy <= h and dx <= w

    if mask is not None:
        mask = mask.astype(np.float64)

    output = im

    if dx < 0:
        output, mask = seams_removal(output, -dx, mask, vis)

    elif dx > 0:
        output, mask = seams_insertion(output, dx, mask, vis)

    if dy < 0:
        output = rotate_image(output, True)
        if mask is not None:
            mask = rotate_image(mask, True)
        output, mask = seams_removal(output, -dy, mask, vis, rot=True)
        output = rotate_image(output, False)

    elif dy > 0:
        output = rotate_image(output, True)
        if mask is not None:
            mask = rotate_image(mask, True)
        output, mask = seams_insertion(output, dy, mask, vis, rot=True)
        output = rotate_image(output, False)

    return output


def object_removal(im, rmask, mask=None, vis=False, horizontal_removal=False):
    im = im.astype(np.float64)
    rmask = rmask.astype(np.float64)
    if mask is not None:
        mask = mask.astype(np.float64)
    output = im

    h, w = im.shape[:2]

    if horizontal_removal:
        output = rotate_image(output, True)
        rmask = rotate_image(rmask, True)
        if mask is not None:
            mask = rotate_image(mask, True)

    while len(np.where(rmask > MASK_THRESHOLD)[0]) > 0:
        seam_idx, boolmask = get_minimum_seam(output, mask, rmask)
        if vis:
            visualize(output, boolmask, rotate=horizontal_removal)            
        output = remove_seam(output, boolmask)
        rmask = remove_seam_grayscale(rmask, boolmask)
        if mask is not None:
            mask = remove_seam_grayscale(mask, boolmask)

    num_add = (h if horizontal_removal else w) - output.shape[1]
    output, mask = seams_insertion(output, num_add, mask, vis, rot=horizontal_removal)
    if horizontal_removal:
        output = rotate_image(output, False)

    return output        



def s_image(im,mask,vs,hs,mode="resize"):
    im = cv2.cvtColor(im, cv2.COLOR_RGBA2RGB)
    mask = 255-mask[:,:,3]
    h, w = im.shape[:2]
    if SHOULD_DOWNSIZE and w > DOWNSIZE_WIDTH:
        im = resize(im, width=DOWNSIZE_WIDTH)
        if mask is not None:
            mask = resize(mask, width=DOWNSIZE_WIDTH)

    # image resize mode
    if mode=="resize":
        dy = hs#reverse
        dx = vs#reverse
        assert dy is not None and dx is not None
        output = seam_carve(im, dy, dx, mask, False)
        

    # object removal mode
    elif mode=="remove":
        assert mask is not None
        output = object_removal(im, mask, None, False, True)
        
    return output


##### Inpainting helper code

def run(image, mask, progress_callback=None):
    """
    image: [C, H, W]
    mask: [1, H, W]
    return: BGR IMAGE
    """
    origin_height, origin_width = image.shape[1:]
    image = pad_img_to_modulo(image, mod=8)
    mask = pad_img_to_modulo(mask, mod=8)

    mask = (mask > 0) * 1
    image = torch.from_numpy(image).unsqueeze(0).to(device)
    mask = torch.from_numpy(mask).unsqueeze(0).to(device)

    if progress_callback:
        progress_callback(0.35, "AI đang xóa vật thể...")

    start = time.time()
    with _INFER_LOCK:
        with torch.no_grad():
            inpainted_image = model(image, mask)

    print(f"process time: {(time.time() - start)*1000}ms")
    if progress_callback:
        progress_callback(0.85, "Đang hoàn thiện kết quả...")

    cur_res = inpainted_image[0].permute(1, 2, 0).detach().cpu().numpy()
    cur_res = cur_res[0:origin_height, 0:origin_width, :]
    cur_res = np.clip(cur_res * 255, 0, 255).astype("uint8")
    # LaMa JIT output is RGB (same as input)
    return cur_res


def get_args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


# Fixed crop for small corner logos: only run LaMa on this patch, then paste back.
INPAINT_CORNER_CROP_SIZE = 250


def _bottom_right_crop_box(height: int, width: int, size: int = INPAINT_CORNER_CROP_SIZE):
    """Return (y0, y1, x0, x1) for a bottom-right crop of at most ``size`` px."""
    ch = min(int(size), int(height))
    cw = min(int(size), int(width))
    y0 = int(height) - ch
    x0 = int(width) - cw
    return y0, y0 + ch, x0, x0 + cw


def _prepare_rgb_and_mask(image, mask):
    """Normalize inputs to RGB uint8 HxWx3 and mask uint8 HxW."""
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        image = np.ascontiguousarray(image)
    else:
        raise ValueError(f"Expected RGB/RGBA image, got shape {image.shape}")

    if mask.ndim == 3:
        mask = mask[:, :, 3] if mask.shape[2] == 4 else mask[:, :, 0]
    mask = np.ascontiguousarray(mask.astype("uint8"))

    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Mask size {mask.shape[:2]} does not match image size {image.shape[:2]}"
        )
    return image, mask


def _inpaint_full(image_rgb: np.ndarray, mask_u8: np.ndarray, progress_callback=None):
    image_n = norm_img(image_rgb)
    mask_n = norm_img(mask_u8)
    return run(image_n, mask_n, progress_callback=progress_callback)


def process_inpaint(
    image,
    mask,
    progress_callback=None,
    crop_size: int = INPAINT_CORNER_CROP_SIZE,
):
    """Inpaint masked region.

    For speed with corner logos: crop bottom-right ``crop_size``×``crop_size``
    from both image and mask, run the model on that patch only, then paste
    the result back into the full-resolution frame.

    image: HxWx3 RGB or HxWx4 RGBA uint8
    mask: HxW or HxWxC uint8, where >0 means "remove / inpaint"
    """
    def report(pct, msg):
        if progress_callback:
            progress_callback(pct, msg)

    report(0.05, "Đang chuẩn bị ảnh...")
    image, mask = _prepare_rgb_and_mask(image, mask)
    h, w = image.shape[:2]
    painted = int(np.count_nonzero(mask))
    print(f"Origin image shape: {(h, w)}, mask>0: {painted}")

    if painted == 0:
        report(1.0, "Hoàn tất!")
        return image.copy()

    # Prefer bottom-right crop when mask intersects that region.
    use_crop = crop_size is not None and crop_size > 0 and (h > crop_size or w > crop_size)
    if use_crop:
        y0, y1, x0, x1 = _bottom_right_crop_box(h, w, crop_size)
        mask_crop = mask[y0:y1, x0:x1]
        if int(np.count_nonzero(mask_crop)) > 0:
            report(0.12, f"Crop góc phải dưới {y1 - y0}×{x1 - x0}...")
            img_crop = image[y0:y1, x0:x1]
            print(
                f"Inpaint crop BR [{y0}:{y1}, {x0}:{x1}] "
                f"size={(y1 - y0, x1 - x0)} mask>0={int(np.count_nonzero(mask_crop))}"
            )
            out_crop = _inpaint_full(img_crop, mask_crop, progress_callback=progress_callback)
            out = image.copy()
            out[y0:y1, x0:x1] = out_crop
            report(0.95, "Đang ghép lại ảnh gốc...")
            report(1.0, "Hoàn tất!")
            return out
        print("Mask không nằm trong crop góc phải dưới — fallback full frame")

    report(0.15, "Đang chuẩn bị vùng cần xóa...")
    res_np_img = _inpaint_full(image, mask, progress_callback=progress_callback)
    report(0.95, "Đang xuất ảnh kết quả...")
    report(1.0, "Hoàn tất!")
    return res_np_img
