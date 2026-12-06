"""Ứng dụng web demo: phân đoạn người đi bộ bằng LR-ASPP + MobileNetV3-Large, chạy bằng ONNX Runtime.

Chạy:  .venv/bin/python app.py              (tự mở trình duyệt tại http://127.0.0.1:8000)
       .venv/bin/python app.py --port 8080 --no-browser
Máy chủ dùng thư viện chuẩn của Python cùng numpy, Pillow và onnxruntime; giao diện HTML/CSS/JS thuần nằm trong web/.
Ngưỡng, màu và độ đậm lớp phủ được áp dụng ngay trên trình duyệt, máy chủ chỉ chạy mô hình.
"""
import argparse
import base64
import functools
import io
import json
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

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
ONNX_PATH = ROOT / "lraspp_mobilenetv3_pennfudan.onnx"
DATA = ROOT / "data" / "PennFudanPed"
IMG_SIZE = 384
THRESHOLD = 0.5
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_SIDE = 1280                     # ảnh lớn hơn được thu nhỏ trước khi suy luận và hiển thị
MAX_BODY = 21 * 1024 * 1024         # ảnh tối đa 15 MB, sau khi mã hóa base64 còn lớn hơn khoảng 4/3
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
                         "  .venv/bin/python app.py\n"
                         "hoặc cài thư viện:  pip install -r requirements.txt")
    if not ONNX_PATH.exists():
        raise SystemExit(f"Không tìm thấy tệp mô hình {ONNX_PATH.name}. Hãy chạy notebook để xuất lại tệp ONNX.")
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    sess.run(None, {"input": np.zeros((1, 3, IMG_SIZE, IMG_SIZE), np.float32)})   # khởi động để đo thời gian ổn định
    return sess


SESSION = None
_infer_lock = threading.Lock()      # chạy lần lượt để thời gian đo không bị các yêu cầu khác làm nhiễu


def preprocess(img):
    """Resize về 384x384, chuẩn hóa theo ImageNet, trả về mảng NCHW float32."""
    x = np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None]


def predict(x):
    """Trả về (bản đồ xác suất 384x384, thời gian suy luận ms)."""
    with _infer_lock:
        t0 = time.perf_counter()
        prob = SESSION.run(None, {"input": x})[0][0, 0]
        return prob, (time.perf_counter() - t0) * 1000


def eval_iou(sid):
    """IoU lớp người theo giao thức đánh giá của notebook: ảnh và nhãn ở 384 × 384, ngưỡng 0,5."""
    img = to_rgb(Image.open(DATA / "PNGImages" / f"{sid}.png"))
    gt = np.asarray(Image.open(DATA / "PedMasks" / f"{sid}_mask.png").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)) > 0
    pred = predict(preprocess(img))[0] > THRESHOLD
    return float((pred & gt).sum() / max((pred | gt).sum(), 1))


# ----------------------------------------------------------------------------- ảnh
def to_rgb(img):
    """Xoay theo EXIF và ghép ảnh có nền trong suốt lên nền trắng."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return img.convert("RGB")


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
    img = ImageOps.fit(to_rgb(Image.open(sample_path(sid))), (240, 180))     # cắt cho kín khung 4:3
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def samples():
    """Ảnh mẫu là 25 ảnh tập test Penn-Fudan, kèm IoU từng ảnh ở 384 × 384."""
    hint = None if TEST else ("Chưa có dữ liệu Penn-Fudan trong thư mục data/. Hãy giải nén PennFudanPed.zip "
                              "vào data/PennFudanPed (notebook tự tải tệp này khi chạy).")
    return {"hint": hint, "items": [{"id": n, "label": n, "iou": EVAL_IOU.get(n)} for n in TEST]}


def analyze(req):
    """Chạy mô hình cho một ảnh mẫu ({"sample": id}) hoặc ảnh tải lên ({"image": data URL})."""
    t0 = time.perf_counter()
    if not isinstance(req, dict):
        raise UserError("Yêu cầu không hợp lệ.")
    sid = str(req["sample"]) if req.get("sample") else None
    if sid:
        path = sample_path(sid)
        if path is None:
            raise UserError("Không có ảnh mẫu này.")
        img, name = to_rgb(Image.open(path)), sid
    else:
        raw = str(req.get("image", ""))
        img = to_rgb(Image.open(io.BytesIO(base64.b64decode(raw.split(",", 1)[-1]))))
        name = str(req.get("name") or "Ảnh tải lên")[:80]
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    x = preprocess(img)
    t1 = time.perf_counter()
    prob_small, infer_ms = predict(x)
    t2 = time.perf_counter()
    prob = np.asarray(Image.fromarray(prob_small).resize(img.size, Image.BILINEAR))     # về kích thước ảnh
    res = {"name": name, "sample": sid, "width": img.width, "height": img.height,
           "image": data_url(img, "JPEG"),
           "prob": data_url(Image.fromarray(np.clip(prob * 255 + 0.5, 0, 255).astype(np.uint8)), "PNG"),
           "gt": None, "iou_eval": EVAL_IOU.get(sid) if sid else None}
    if sid in TEST:      # nhãn gốc: mỗi người một mã màu, gộp lại thành mặt nạ nhị phân
        gt = np.asarray(Image.open(DATA / "PedMasks" / f"{sid}_mask.png")) > 0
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
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_BODY:
            return self.send_json({"error": "Ảnh quá lớn. Hãy chọn ảnh dưới 15 MB."}, 413)
        try:
            self.send_json(analyze(json.loads(self.rfile.read(size) or b"{}")))
        except UserError as e:
            self.send_json({"error": str(e)}, 400)
        except (UnidentifiedImageError, ValueError, OSError):     # base64 hỏng, không phải ảnh, JSON sai
            self.send_json({"error": "Không đọc được tệp này. Hãy chọn ảnh JPG, PNG hoặc WebP."}, 400)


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
        raise SystemExit(f"Không mở được cổng {args.port} ({e}). Hãy thử: .venv/bin/python app.py --port 8080")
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
