# Phân đoạn ngữ nghĩa người đi bộ gọn nhẹ: MobileNetV3-Large + LR-ASPP trên Penn-Fudan

Báo cáo kết thúc học phần Học sâu.

| Tệp / thư mục | Nội dung |
|---|---|
| `pedestrian-segmentation-lraspp.ipynb` | Notebook thực nghiệm đầy đủ (dữ liệu → huấn luyện 3 hạt giống → đánh giá → xuất ONNX), đã chạy trọn vẹn và lưu mọi đầu ra |
| `lraspp_mobilenetv3_pennfudan.onnx` | Mô hình đã huấn luyện (ONNX opset 17), dùng cho ứng dụng web |
| `app.py`, `web/` | Ứng dụng web demo, chạy bằng ONNX Runtime |
| `thesis_mobilenetv3_lraspp.docx` | Báo cáo (không kèm trong repo) |
| `presentation_slides.pptx` | Slide thuyết trình (không kèm trong repo) |
| `data/PennFudanPed/` | Tập Penn-Fudan, không kèm theo vì điều khoản của tập dữ liệu không cho đăng lại; notebook tự tải từ trang chính thức |

## Chạy ứng dụng web

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py              # tự mở trình duyệt tại http://127.0.0.1:8000
```

Trên fish có thể kích hoạt môi trường bằng `source .venv/bin/activate.fish` rồi chạy `python app.py`; trên bash/zsh dùng
`source .venv/bin/activate`. Tùy chọn: `--port 8080`, `--no-browser`.

Ứng dụng chỉ cần `numpy`, `pillow` và `onnxruntime`. Thư viện 25 ảnh mẫu (tập test, kèm nhãn gốc để so sánh) cần dữ liệu trong
`data/PennFudanPed`; không có dữ liệu thì vẫn tải ảnh của mình lên được.

- Nguồn ảnh: kéo thả, chọn tệp, dán (Ctrl+V), hoặc thư viện ảnh tập test kèm IoU từng ảnh.
- Bốn chế độ xem: song song, lớp phủ, bản đồ xác suất, so với nhãn gốc (đúng / thừa / thiếu, IoU tính lại theo ngưỡng).
- Bảng hiệu năng: thời gian suy luận, FPS, diện tích người đi bộ, IoU, tổng thời gian.
- Ngưỡng, màu và độ đậm áp dụng ngay trên trình duyệt, không chạy lại mô hình.
- Font Saira và Be Vietnam Pro (SIL OFL 1.1) đóng gói trong `web/assets/fonts/`, chạy được khi không có mạng.

## Chạy lại notebook

Notebook được chạy trên Modal (GPU NVIDIA H100 80 GB, CPU 64 luồng, Python 3.12, PyTorch 2.8.0 + CUDA 12.9); toàn bộ
notebook (7 thí nghiệm, lặp lại 3 hạt giống, đo độ trễ CPU 4/64 luồng và GPU, xuất ONNX) mất khoảng 14 phút. Ô đầu tiên tự cài
`onnx`, `onnxruntime` và `thop`; dữ liệu và trọng số ImageNet (timm, có kiểm tra mã băm) được tải tự động.

Khi chạy, notebook ghi checkpoint, lịch sử huấn luyện và hình vào thư mục làm việc `outputs/`; đây là sản phẩm phụ (đã có trong
`.gitignore`), mọi số liệu dùng trong báo cáo và slide đều được in ngay trong notebook. Đặt `FORCE_RETRAIN = True` để huấn luyện
lại khi `outputs/` đã có checkpoint. Huấn luyện trên GPU không tất định hoàn toàn, nên chạy lại sẽ cho số liệu lệch nhẹ.
