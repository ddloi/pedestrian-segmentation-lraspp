"""Ứng dụng web demo: phân đoạn người đi bộ bằng LR-ASPP + MobileNetV3-Large, chạy bằng ONNX Runtime.

Chạy:
  Windows:     .venv\\Scripts\\python app.py
  Linux/macOS: .venv/bin/python app.py
  Tùy chọn:    --port 8080 --no-browser
Máy chủ dùng thư viện chuẩn của Python cùng numpy, Pillow và onnxruntime; giao diện HTML/CSS/JS thuần nằm trong web/.
Ngưỡng, màu và độ đậm lớp phủ được áp dụng ngay trên trình duyệt, máy chủ chỉ chạy mô hình.
"""
import argparse
import base64
import binascii
import functools
import io
import json
import os
import sys
import threading
import time
import webbrowser

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from segmentation_pipeline import (
    IMG_SIZE,
    MAX_SIDE,
    MEAN,
    STD,
    THRESHOLD,
    compute_fg_iou,
    limit_image_side,
    preprocess,
    prob_to_mask,
    prob_to_uint8,
    resize_prob,
    run_onnx,
    to_rgb,
)

ROOT = Path(__file__).resolve().parent
WEB = (ROOT / "web").resolve()
ONNX_PATH = ROOT / "lraspp_mobilenetv3_pennfudan.onnx"
DATA = ROOT / "data" / "PennFudanPed"
MAX_IMAGE_BYTES = 15 * 1024 * 1024  # tệp ảnh giải mã tối đa 15 MB
MAX_BODY = 21 * 1024 * 1024         # payload JSON tối đa ~21 MB (base64 lớn hơn khoảng 4/3)
MAX_IMAGE_DIM = 8192                # giới hạn chiều rộng/cao tránh cạn kiệt bộ nhớ khi giải mã
MAX_IMAGE_PIXELS = 25_000_000       # giới hạn 25 triệu điểm ảnh (chặn decompression bomb)
ALLOWED_MIME = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
STATIC = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
          ".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp", ".woff2": "font/woff2",
          ".json": "application/json", ".txt": "text/plain; charset=utf-8"}

# Số liệu in trong notebook (lần chạy mới nhất trên Modal). Khi chạy lại notebook, chỉ cần sửa các số dưới đây.
RESULTS = {
    "cpu": "CPU 4 luồng",           # cấu hình CPU của các cột độ trễ (mô phỏng máy tính thông thường)
    "models": [
        # tên hiển thị, mIoU, Dice (tập test, trung bình 3 hạt giống), tham số (triệu), GFLOPs, độ trễ CPU PyTorch (ms)
        ("LR-ASPP + MobileNetV3-Large", 0.8585, 0.8740, 3.2181, 2.3389, 23.92),
        ("DeepLabV3 + MobileNetV3-Large", 0.8591, 0.8745, 11.0203, 11.1878, 37.69),
        ("FCN + ResNet-50", 0.8925, 0.9063, 32.9468, 156.2184, 311.48),
    ],
    "deployed_miou": 0.8593,       # mIoU tập test của mô hình đang chạy (lần huấn luyện seed 42)
    "onnx_mb": 12.87,               # kích thước tệp .onnx
    "ort_ms": 9.68,                 # độ trễ ONNX Runtime, cùng cấu hình CPU
    "agree": 1.0,                   # tỉ lệ điểm ảnh mặt nạ trùng khớp giữa PyTorch và ONNX Runtime
}


class UserError(ValueError):
    """Lỗi do dữ liệu người dùng gửi lên; thông báo được hiển thị nguyên văn trên giao diện."""
    status_code = 400


class PayloadTooLargeError(UserError):
    status_code = 413


class UnsupportedMediaError(UserError):
    status_code = 415


def _python_cmd():
    return r".venv\Scripts\python app.py" if os.name == "nt" else ".venv/bin/python app.py"


# ----------------------------------------------------------------------------- dữ liệu
def test_split():
    """25 ảnh tập test giống notebook: sắp xếp tên ảnh, hoán vị bằng RandomState(42), bỏ 120 ảnh train + 25 ảnh val."""
    names = sorted(p.stem for p in (DATA / "PNGImages").glob("*.png"))
    if len(names) != 170:
        return []
    perm = np.random.RandomState(42).permutation(len(names))
    return [names[i] for i in perm[145:]]


TEST = test_split()
EVAL_IOU = {}                       # IoU lớp người của từng ảnh test, tính khi máy chủ khởi động


# ----------------------------------------------------------------------------- mô hình
def load_model():
    """Nạp mô hình ONNX một lần; thiếu thư viện hoặc thiếu tệp thì dừng kèm hướng dẫn."""
    try:
        import onnxruntime as ort
    except ImportError:
        raise SystemExit("Thiếu thư viện onnxruntime. Hãy chạy bằng môi trường ảo của dự án:\n"
                         f"  {_python_cmd()}\n"
                         "hoặc cài thư viện:  pip install -r requirements.txt")
    if not ONNX_PATH.exists():
        raise SystemExit(f"Không tìm thấy tệp mô hình {ONNX_PATH.name}. Hãy chạy notebook để xuất lại tệp ONNX.")
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    sess.run(None, {"input": np.zeros((1, 3, IMG_SIZE, IMG_SIZE), np.float32)})   # khởi động để đo thời gian ổn định
    return sess


SESSION = None
_infer_lock = threading.Lock()      # chạy lần lượt để thời gian đo không bị các yêu cầu khác làm nhiễu


def predict(x):
    """Trả về (bản đồ xác suất 384x384, thời gian suy luận ms)."""
    with _infer_lock:
        t0 = time.perf_counter()
        prob = run_onnx(SESSION, x)
        return prob, (time.perf_counter() - t0) * 1000


def eval_iou(sid):
    """IoU lớp người theo giao thức đánh giá của notebook: ảnh và nhãn ở 384 × 384, ngưỡng 0,5."""
    with Image.open(DATA / "PNGImages" / f"{sid}.png") as im:
        img = to_rgb(im)
    with Image.open(DATA / "PedMasks" / f"{sid}_mask.png") as mask_im:
        gt = np.asarray(mask_im.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)) > 0
    pred = prob_to_mask(predict(preprocess(img))[0], THRESHOLD)
    return compute_fg_iou(pred, gt)


# ----------------------------------------------------------------------------- ảnh
def data_url(img, fmt):
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.save(buf, "JPEG", quality=90)
    else:
        img.save(buf, "PNG", compress_level=1)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def sample_path(sid):
    return DATA / "PNGImages" / f"{sid}.png" if sid in TEST else None


@functools.lru_cache(maxsize=64)
def thumbnail(sid):
    with Image.open(sample_path(sid)) as im:
        img = ImageOps.fit(to_rgb(im), (240, 180))     # cắt cho kín khung 4:3
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def samples():
    """Ảnh mẫu là 25 ảnh tập test Penn-Fudan, kèm IoU từng ảnh ở 384 × 384."""
    hint = None if TEST else ("Chưa có dữ liệu Penn-Fudan trong thư mục data/. Hãy chạy "
                              "`python scripts/download_pennfudan.py` hoặc giải nén PennFudanPed.zip vào data/PennFudanPed.")
    return {"hint": hint, "items": [{"id": n, "label": n, "iou": EVAL_IOU.get(n)} for n in TEST]}


def _decode_uploaded_image(raw_image):
    """Giải mã và kiểm tra an toàn (định dạng, dung lượng, số điểm ảnh) cho ảnh tải lên."""
    if not isinstance(raw_image, str) or not raw_image.strip():
        raise UserError("Thiếu dữ liệu ảnh tải lên.")

    if raw_image.startswith("data:"):
        if "," not in raw_image:
            raise UserError("Data URL của ảnh không hợp lệ.")
        header, payload = raw_image.split(",", 1)
        meta = header[5:].lower()
        parts = [p.strip() for p in meta.split(";") if p.strip()]
        mime = parts[0] if parts else ""
        if "base64" not in parts[1:]:
            raise UserError("Dữ liệu ảnh phải được mã hóa base64.")
        if mime not in ALLOWED_MIME:
            raise UnsupportedMediaError("Định dạng ảnh không được hỗ trợ. Chỉ chấp nhận JPG, PNG hoặc WebP.")
    else:
        payload = raw_image

    payload_clean = "".join(payload.split())
    if not payload_clean:
        raise UserError("Tệp ảnh trống.")
    if (len(payload_clean) * 3) // 4 - 2 > MAX_IMAGE_BYTES:
        raise PayloadTooLargeError("Ảnh quá lớn. Hãy chọn ảnh dưới 15 MB.")

    try:
        img_bytes = base64.b64decode(payload_clean, validate=True)
    except (binascii.Error, ValueError):
        raise UserError("Không giải mã được dữ liệu ảnh base64.")

    if not img_bytes:
        raise UserError("Tệp ảnh trống.")
    if len(img_bytes) > MAX_IMAGE_BYTES:
        raise PayloadTooLargeError("Ảnh quá lớn. Hãy chọn ảnh dưới 15 MB.")

    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            if im.format not in ALLOWED_FORMATS:
                raise UnsupportedMediaError("Định dạng ảnh không được hỗ trợ. Chỉ chấp nhận JPG, PNG hoặc WebP.")
            w, h = im.size
            if w <= 0 or h <= 0:
                raise UserError("Kích thước ảnh không hợp lệ.")
            if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM or (w * h) > MAX_IMAGE_PIXELS:
                raise UserError(
                    f"Kích thước ảnh ({w} × {h} px) vượt quá giới hạn cho phép "
                    f"(tối đa {MAX_IMAGE_DIM} px mỗi cạnh và {MAX_IMAGE_PIXELS // 1_000_000} triệu điểm ảnh)."
                )
            im.load()
            return to_rgb(im)
    except UserError:
        raise
    except Image.DecompressionBombError:
        raise UserError("Kích thước ảnh vượt quá giới hạn an toàn bộ nhớ.")
    except (UnidentifiedImageError, OSError, ValueError):
        raise UserError("Không đọc được tệp ảnh này. Hãy chọn ảnh JPG, PNG hoặc WebP hợp lệ.")


def analyze(req):
    """Chạy mô hình cho một ảnh mẫu ({"sample": id}) hoặc ảnh tải lên ({"image": data URL})."""
    t0 = time.perf_counter()
    if not isinstance(req, dict):
        raise UserError("Yêu cầu không hợp lệ.")
    raw_sample = req.get("sample")
    if raw_sample is not None and not isinstance(raw_sample, str):
        raise UserError("Mã ảnh mẫu không hợp lệ.")
    sid = raw_sample or None
    if sid:
        path = sample_path(sid)
        if path is None:
            raise UserError("Không có ảnh mẫu này.")
        with Image.open(path) as im:
            img, name = to_rgb(im), sid
    else:
        img = _decode_uploaded_image(req.get("image"))
        raw_name = req.get("name")
        clean_name = "".join(ch for ch in str(raw_name) if ch >= " ") if raw_name else ""
        name = (clean_name.strip() or "Ảnh tải lên")[:80]
    img = limit_image_side(img, MAX_SIDE)
    x = preprocess(img)
    t1 = time.perf_counter()
    prob_small, infer_ms = predict(x)
    t2 = time.perf_counter()
    prob = resize_prob(prob_small, img.size)     # về kích thước ảnh
    res = {"name": name, "sample": sid, "width": img.width, "height": img.height,
           "image": data_url(img, "JPEG"),
           "prob": data_url(Image.fromarray(prob_to_uint8(prob)), "PNG"),
           "gt": None, "iou_eval": EVAL_IOU.get(sid) if sid else None}
    if sid in TEST:      # nhãn gốc: mỗi người một mã màu, gộp lại thành mặt nạ nhị phân
        with Image.open(DATA / "PedMasks" / f"{sid}_mask.png") as mask_im:
            gt = np.asarray(mask_im) > 0
        res["gt"] = data_url(Image.fromarray((gt * 255).astype(np.uint8)).resize(img.size, Image.NEAREST), "PNG")
    t3 = time.perf_counter()
    res.update(pre_ms=(t1 - t0) * 1000, infer_ms=infer_ms, post_ms=(t3 - t2) * 1000, server_ms=(t3 - t0) * 1000)
    return res


# ----------------------------------------------------------------------------- trang chính
def vn(x, nd=1):
    """Số kiểu Việt Nam (giống báo cáo): dấu phẩy thập phân, dấu chấm phân cách hàng nghìn."""
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def page_tokens():
    """Số liệu trong RESULTS để điền vào web/index.html."""
    models = RESULTS["models"]
    m, d, f = models
    p_max, ms_max = max(r[3] for r in models), max(r[5] for r in models)
    rows = []
    for r in models:
        pick = r is m
        rows.append(
            ('<tr class="is-pick">' if pick else "<tr>") + f'<th scope="row">{r[0]}'
            + (' <span class="pick">Đề xuất</span>' if pick else "") + "</th>"
            + f'<td data-label="mIoU (%)">{vn(r[1] * 100, 2)}</td>'
            + f'<td data-label="Dice (%)">{vn(r[2] * 100, 2)}</td>'
            + f'<td data-label="Tham số (triệu)"><span class="bar" style="--w:{r[3] / p_max * 100:.1f}%"></span>'
            + f'{vn(r[3], 2)}</td><td data-label="GFLOPs">{vn(r[4], 2)}</td>'
            + f'<td data-label="CPU (ms/ảnh)"><span class="bar" style="--w:{r[5] / ms_max * 100:.1f}%"></span>'
            + f'{vn(r[5], 1)}</td></tr>')
    ort_ms = RESULTS["ort_ms"]
    return {
        "params": vn(m[3], 2), "miou": vn(m[1] * 100, 2), "deployed_miou": vn(RESULTS["deployed_miou"] * 100, 2),
        "ort_ms": vn(ort_ms, 1), "torch_ms": vn(m[5], 1),
        "ort_speedup": vn(m[5] / ort_ms, 1), "ort_bar": f"{ort_ms / m[5] * 100:.1f}%", "cpu": RESULTS["cpu"],
        "agree": vn(RESULTS["agree"] * 100, 0), "onnx_mb": vn(RESULTS["onnx_mb"], 1),
        "fcn_params_x": vn(f[3] / m[3], 0), "fcn_gap": vn((f[1] - m[1]) * 100, 1),
        "dl_params_x": vn(d[3] / m[3], 1), "dl_flops_x": vn(d[4] / m[4], 1), "dl_speed_x": vn(d[5] / m[5], 1),
        "rows": "\n".join(rows),
    }


def render_index():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for k, v in page_tokens().items():
        html = html.replace("{{" + k + "}}", str(v))
    return html.encode("utf-8")


# ----------------------------------------------------------------------------- máy chủ HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):   # không in mỗi yêu cầu, tránh làm rối terminal khi thuyết trình
        pass

    def send(self, body, ctype, status=200, cache="no-cache"):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, status=200):
        self.send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            return self.send(render_index(), "text/html; charset=utf-8")
        if path == "/api/samples":
            return self.send_json(samples())
        if path.startswith("/api/thumb/"):
            sid = path.rsplit("/", 1)[-1]
            if sample_path(sid) is None:
                return self.send_json({"error": "Không có ảnh mẫu này."}, 404)
            return self.send(thumbnail(sid), "image/jpeg", cache="max-age=3600")
        file = (WEB / path.lstrip("/")).resolve()
        if WEB in file.parents and file.is_file() and file.suffix in STATIC:
            cache = "max-age=86400" if file.suffix in (".woff2", ".webp", ".jpg", ".png") else "no-cache"
            return self.send(file.read_bytes(), STATIC[file.suffix], cache=cache)
        self.send_json({"error": "Không tìm thấy."}, 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self.send_json({"error": "Không tìm thấy."}, 404)
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return self.send_json({"error": "Thiếu header Content-Length."}, 400)
        try:
            size = int(raw_len)
        except ValueError:
            return self.send_json({"error": "Giá trị Content-Length không hợp lệ."}, 400)
        if size <= 0:
            return self.send_json({"error": "Nội dung yêu cầu trống hoặc không hợp lệ."}, 400)
        if size > MAX_BODY:
            return self.send_json({"error": "Ảnh quá lớn. Hãy chọn ảnh dưới 15 MB."}, 413)
        try:
            raw_body = self.rfile.read(size)
            if len(raw_body) != size:
                return self.send_json({"error": "Dữ liệu gửi lên không đầy đủ."}, 400)
            req = json.loads(raw_body.decode("utf-8"))
            self.send_json(analyze(req))
        except UserError as e:
            self.send_json({"error": str(e)}, e.status_code)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_json({"error": "Dữ liệu JSON không hợp lệ."}, 400)
        except (UnidentifiedImageError, Image.DecompressionBombError, ValueError, OSError):
            self.send_json({"error": "Không đọc được tệp này. Hãy chọn ảnh JPG, PNG hoặc WebP."}, 400)
        except Exception:
            self.send_json({"error": "Lỗi máy chủ khi xử lý ảnh."}, 500)


def main():
    global SESSION
    ap = argparse.ArgumentParser(description="Ứng dụng web demo phân đoạn người đi bộ (LR-ASPP + MobileNetV3-Large).")
    ap.add_argument("--host", default="127.0.0.1", help="địa chỉ lắng nghe (mặc định 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="cổng (mặc định 8000)")
    ap.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    args = ap.parse_args()

    print("Đang nạp mô hình ONNX ...")
    SESSION = load_model()
    if TEST:
        print(f"Đang tính IoU cho {len(TEST)} ảnh tập test ...")
        EVAL_IOU.update({sid: eval_iou(sid) for sid in TEST})
    else:
        print("  Chưa có dữ liệu Penn-Fudan trong data/: vẫn tải ảnh lên được, nhưng không có thư viện ảnh mẫu.")
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as e:
        raise SystemExit(f"Không mở được cổng {args.port} ({e}). Hãy thử: {_python_cmd()} --port 8080")
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}"
    print(f"Ứng dụng đang chạy tại {url}  (nhấn Ctrl+C để dừng)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng ứng dụng.")


if __name__ == "__main__":
    main()
