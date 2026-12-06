# Phân đoạn ngữ nghĩa người đi bộ gọn nhẹ: MobileNetV3-Large + LR-ASPP trên Penn-Fudan

Báo cáo kết thúc học phần Học sâu.

| Tệp / thư mục | Nội dung |
|---|---|
| `pedestrian-segmentation-lraspp.ipynb` | Notebook thực nghiệm đầy đủ (dữ liệu → huấn luyện 3 hạt giống → đánh giá → xuất ONNX), đã chạy trọn vẹn và lưu mọi đầu ra |
| `lraspp_mobilenetv3_pennfudan.onnx` | Mô hình đã huấn luyện (ONNX opset 17, 12,87 MB), dùng cho ứng dụng web |
| `segmentation_pipeline.py` | Tiện ích tiền xử lý, hậu xử lý và suy luận ONNX dùng chung (chuẩn hóa ImageNet 384×384, ngưỡng 0,5) |
| `app.py`, `web/` | Ứng dụng web demo chạy bằng ONNX Runtime, có xác thực định dạng/dung lượng/kích thước ảnh tải lên |
| `scripts/download_pennfudan.py` | Script tải và kiểm tra mã băm SHA-256 tập dữ liệu Penn-Fudan (không lưu dữ liệu trong repo) |
| `tests/test_pipeline.py` | Kiểm thử đơn vị (`unittest`) cho tiền xử lý, hậu xử lý, suy luận ONNX và xác thực API web |
| `thesis_mobilenetv3_lraspp.docx` | Báo cáo (không đưa lên GitHub, nằm trong `.gitignore`) |
| `presentation_slides.pptx` | Slide thuyết trình (không đưa lên GitHub, nằm trong `.gitignore`) |
| `data/PennFudanPed/` | Tập Penn-Fudan, không kèm theo vì điều khoản của tập dữ liệu không cho phân phối lại |

## Chạy ứng dụng web

Các thư viện cần thiết đã được ghim phiên bản trong `requirements.txt` (`numpy==2.5.4`, `pillow==13.0.0`, `onnxruntime==1.31.0`).

### Windows (PowerShell / Command Prompt)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python app.py              # tự mở trình duyệt tại http://127.0.0.1:8000
```

Tùy chọn: `.venv\Scripts\python app.py --port 8080 --no-browser`.

### Linux / macOS (bash / zsh / fish)

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py              # tự mở trình duyệt tại http://127.0.0.1:8000
```

Trên fish có thể kích hoạt môi trường bằng `source .venv/bin/activate.fish` rồi chạy `python app.py`; trên bash/zsh dùng `source .venv/bin/activate`. Tùy chọn: `--port 8080`, `--no-browser`.

### Tải tập dữ liệu Penn-Fudan (tùy chọn cho thư viện 25 ảnh mẫu)

Thư viện 25 ảnh mẫu (tập test, kèm nhãn gốc để so sánh) cần dữ liệu trong `data/PennFudanPed`; không có dữ liệu thì vẫn tải ảnh của mình lên được. Vì điều khoản của tập dữ liệu không cho phân phối lại, thư mục `data/` không nằm trong repo. Có thể tải và kiểm tra toàn vẹn dữ liệu bằng script:

```powershell
# Windows
.venv\Scripts\python scripts\download_pennfudan.py
.venv\Scripts\python scripts\download_pennfudan.py --verify-only
```

```bash
# Linux / macOS
.venv/bin/python scripts/download_pennfudan.py
.venv/bin/python scripts/download_pennfudan.py --verify-only
```

Script tải từ nguồn chính thức (hoặc bản sao GitHub dự phòng), chặn path traversal khi giải nén và kiểm tra số tệp (170 ảnh, 170 mặt nạ, 170 chú thích) cùng mã băm SHA-256 manifest của toàn bộ 340 tệp PNG (`d6780c519bf75529010db330d1feb27900d7d9e92967445237fa5a0d4e993d6f`).

### Tính năng giao diện và kiểm tra đầu vào

- Nguồn ảnh: kéo thả, chọn tệp, dán (`Ctrl+V`), hoặc thư viện 25 ảnh tập test kèm IoU từng ảnh.
- Bốn chế độ xem: song song, lớp phủ, bản đồ xác suất, so với nhãn gốc (đúng / thừa / thiếu, IoU tính lại theo ngưỡng).
- Bảng hiệu năng: thời gian suy luận, FPS, diện tích người đi bộ, IoU, tổng thời gian.
- Ngưỡng, màu và độ đậm áp dụng ngay trên trình duyệt, không chạy lại mô hình.
- Bảo vệ đầu vào ở máy chủ (`app.py`): chỉ chấp nhận JPG, PNG, WebP (kiểm tra cả header MIME lẫn định dạng thực của Pillow), giới hạn tệp tối đa 15 MB, giới hạn kích thước tối đa 8192 px mỗi cạnh và 25 triệu điểm ảnh (chặn decompression bomb), trả về mã lỗi HTTP 4xx JSON rõ ràng.
- Font Saira và Be Vietnam Pro (SIL OFL 1.1) đóng gói trong `web/assets/fonts/`, chạy được khi không có mạng.

## Kiểm thử đơn vị

```powershell
# Windows
.venv\Scripts\python -m unittest discover -s tests -v
```

```bash
# Linux / macOS
.venv/bin/python -m unittest discover -s tests -v
```

Bộ kiểm thử (`15` test) xác minh tiền xử lý (EXIF, alpha compositing, chuẩn hóa ImageNet `384×384`), hậu xử lý (resize xác suất, lượng tử hóa PNG, ngưỡng `0,5`, IoU), suy luận ONNX Runtime (shape tĩnh/động, dải xác suất `[0, 1]`, tính đơn điệu theo ngưỡng) và kiểm tra lỗi HTTP 400/413/415 cho API `/api/predict`.

## Kết quả thực nghiệm (trích từ output đã lưu trong notebook)

Mọi số liệu dưới đây được trích nguyên trạng từ kết quả đã chạy và lưu trong `pedestrian-segmentation-lraspp.ipynb` trên tập test Penn-Fudan (25 ảnh ở kích thước `384×384`, ngưỡng `0,5`).

### So sánh các mô hình (trung bình ± độ lệch chuẩn qua 3 hạt giống `42, 43, 44`)

| Mô hình | mIoU (%) | IoU người (%) | Dice (%) | Tham số (triệu) | GFLOPs | PyTorch CPU 64 luồng (ms / FPS) | PyTorch CPU 4 luồng (ms / FPS) | PyTorch GPU H100 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LR-ASPP + MobileNetV3-Large (đề xuất)** | **85,85 ± 0,18** | **77,62 ± 0,34** | **87,40 ± 0,21** | **3,22** | **2,34** | **17,7 ms (56,5 FPS)** | **23,9 ms (41,8 FPS)** | **2,77** |
| DeepLabV3 + MobileNetV3-Large | 85,91 ± 0,15 | 77,70 ± 0,23 | 87,45 ± 0,15 | 11,02 | 11,19 | 22,8 ms (43,9 FPS) | 37,7 ms (26,5 FPS) | 3,08 |
| FCN + ResNet-50 | 89,25 ± 0,20 | 82,87 ± 0,34 | 90,63 ± 0,21 | 32,95 | 156,22 | 151,9 ms (6,6 FPS) | 311,5 ms (3,2 FPS) | 3,50 |

- Mô hình triển khai là `lraspp_main` (hạt giống `42`): `mIoU = 85,93%` (KTC bootstrap 95%: `84,02–87,75%`), `IoU người = 77,75%` (`75,05–80,38%`), `Dice = 87,48%` (`85,75–89,13%`), `Acc = 95,11%`.
- Mô hình tự cài đặt `LRASPPTuCaiDat` cho kết quả tương đương toán học với torchvision (`max_abs_logit_diff = 0,0` trên cùng trọng số; `mIoU = 85,97%` ở hạt giống `42`).

### Xuất ONNX và tốc độ ONNX Runtime (`1.31.0`, `lraspp_mobilenetv3_pennfudan.onnx`)

| Runtime | Cấu hình CPU | Độ trễ trung bình (ms) | Trung vị (ms) | Tốc độ (FPS) | Trùng khớp mặt nạ với PyTorch |
|---|---|---:|---:|---:|---:|
| PyTorch `2.8.0` | CPU 64 luồng | 17,68 | 17,39 | 56,5 | — |
| **ONNX Runtime `1.31.0`** | **CPU 64 luồng** | **8,92** | **8,93** | **112,1** | **100%** (sai khác tối đa `3,46e-6`) |
| PyTorch `2.8.0` | CPU 4 luồng | 23,92 | 23,58 | 41,8 | — |
| **ONNX Runtime `1.31.0`** | **CPU 4 luồng** | **9,68** | **9,69** | **103,3** | **100%** (`12,87 MB`, opset 17) |

### Thí nghiệm loại bỏ (ablation, 3 hạt giống `42, 43, 44`)

| Cấu hình | mIoU (%) | Dice (%) | Δ mIoU theo cặp (điểm %) |
|---|---:|---:|---:|
| LR-ASPP đầy đủ (đề xuất) | 85,85 ± 0,18 | 87,40 ± 0,21 | — |
| Không tăng cường dữ liệu | 85,49 ± 0,45 | 86,89 ± 0,47 | -0,36 ± 0,30 |
| Chỉ dùng BCE | 85,27 ± 0,37 | 86,77 ± 0,37 | -0,58 ± 0,19 |
| Không tiền huấn luyện (giao thức chung) | 40,46 ± 0,00 | 0,00 ± 0,00 | -45,39 ± 0,18 |

Lưu ý: ở thí nghiệm không tiền huấn luyện (hạt giống `42`), sau khi hiệu chỉnh lại thống kê chạy BatchNorm trên tập train (`recalibrate_bn`, giữ nguyên trọng số), `mIoU` đạt `74,98%` và `Dice` đạt `75,98%`.

## Tái lập thực nghiệm và phần cứng

- **Phần cứng huấn luyện & đo chuẩn (Modal)**: GPU `NVIDIA H100 80GB HBM3`, CPU `GenuineIntel family 6 model 143` (64 luồng; đo thêm cấu hình `4` luồng mô phỏng máy tính phổ thông). Toàn bộ notebook (7 thí nghiệm chính, lặp lại 3 hạt giống, đo độ trễ và xuất ONNX) chạy khoảng 14 phút.
- **Phần mềm notebook**: `Python 3.12.10`, `PyTorch 2.8.0+cu129`, `torchvision 0.23.0+cu129`, `CUDA 12.9`, `onnx 1.23.2`, `onnxruntime 1.31.0`, `numpy 2.5.4`.
- **Phần mềm ứng dụng web kiểm thử cục bộ (Windows)**: `Python 3.13.1`, `numpy==2.5.4`, `pillow==13.0.0`, `onnxruntime==1.31.0` (`requirements.txt`).
- **Hạt giống (seed) và chia dữ liệu**:
  - Hạt giống chính `CFG["seed"] = 42`; lặp lại 3 hạt giống `CFG["seeds"] = (42, 43, 44)` với `seed_everything(seed)` (`random`, `numpy`, `torch`).
  - Chia dữ liệu cố định bằng `np.random.RandomState(42)` trên 170 ảnh sắp theo tên: `120` train / `25` validation / `25` test.
  - Bootstrap 10.000 lần dùng `np.random.default_rng(42)`.
- **Trọng số tiền huấn luyện**: tải từ phát hành `timm` và kiểm tra tiền tố SHA-256 trước khi nạp (`mobilenetv3_large_100_ra-f55367f5.pth`, `resnet50_ram-a26f946b.pth`).

Khi chạy lại notebook, các tệp trung gian (`outputs/`, `weights/`) được tự động tạo và bỏ qua bởi `.gitignore`; mọi số liệu dùng trong báo cáo đã được lưu trong đầu ra của notebook. Đặt `FORCE_RETRAIN = True` nếu muốn huấn luyện lại khi `outputs/` đã có checkpoint. Huấn luyện trên GPU có một số phép toán không tất định hoàn toàn (như cộng nguyên tử trong nội suy song tuyến/cuDNN), nên chạy lại sẽ có sai lệch nhỏ trong phạm vi độ lệch chuẩn theo hạt giống.
