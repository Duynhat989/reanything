# RvAnything

Ứng dụng xóa logo, watermark và vật thể trên **video** và **ảnh** bằng AI (LaMa TorchScript), chạy trên **FastAPI + giao diện Web HTML/CSS/JS**.

## Tính năng chính

- **Chế độ Video (logo cố định)**:
  - Chọn video từ máy (không upload qua trình duyệt) hoặc dán đường dẫn trực tiếp.
  - Kéo chọn frame preview, tô vùng cần xóa bằng HTML5 `<canvas>` hoặc chọn từ danh sách mask đã lưu.
  - Xử lý song song nhiều frame theo batch (`max_workers`) và giữ nguyên âm thanh gốc qua `ffmpeg`.
- **Chế độ Ảnh**:
  - Tải ảnh PNG/JPG, tô vùng cần xóa hoặc dùng mask template, xem so sánh trước/sau và tải ảnh kết quả.
- **Quản lý Mask Template**:
  - Lưu mask từ nét vẽ canvas, đổi tên, xóa và lọc theo độ phân giải.
- **Cài đặt xử lý tự động lưu (`settings.json`)**:
  - Chọn thiết bị (`CUDA`, `Apple MPS`, `CPU`), cỡ bút vẽ, bật/tắt **Crop góc phải dưới** và kích thước khung xử lý (mặc định `250×250 px`, hoặc tắt để chạy full frame).
- **REST API tích hợp**:
  - Swagger Docs tại `/docs`, hỗ trợ xử lý ảnh đồng bộ (`POST /v1/inpaint`) và video bất đồng bộ (`POST /v1/inpaint/video` + `GET /v1/tasks/{task_id}`).

## Cài đặt & Chạy

### 1. Cài đặt thư viện
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Lưu ý**: Cần có `ffmpeg` / `ffprobe` trong PATH (hoặc dùng `imageio-ffmpeg` đi kèm) để giữ âm thanh khi xuất video.

### 2. Khởi chạy ứng dụng
```bash
.venv/bin/python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

Mở trình duyệt tại: **http://127.0.0.1:8000**

## Cấu trúc thư mục

```text
├── api.py              # FastAPI server & REST API + Web UI endpoints
├── web/                # Giao diện HTML/CSS/JS (dark theme)
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── icon.png
├── src/
│   ├── core.py         # Model LaMa & xử lý inpaint
│   ├── video_pipeline.py
│   ├── mask_templates.py
│   └── helper.py
├── assets/
│   └── big-lama.pt     # Model weights
├── inputs/             # Thư mục video/ảnh đầu vào
├── outputs/            # Kết quả xuất ra
└── settings.json       # Cài đặt người dùng (tự động tạo/lưu)
```

## Chạy bằng Docker

```bash
docker compose up -d --build
```
