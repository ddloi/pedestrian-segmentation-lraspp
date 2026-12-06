# Hệ thống thiết kế của giao diện web

Ghi chú ngắn về các quyết định thiết kế của `web/` để dễ bảo trì và trả lời khi được hỏi lúc bảo vệ.

## Bối cảnh

- **Người dùng:** người thuyết trình và hội đồng chấm đồ án, xem trên màn hình máy chiếu hoặc laptop. Đôi khi xem lại trên điện thoại.
- **Việc chính:** chọn ảnh, chạy mô hình, đổi ngưỡng/màu/độ đậm, đọc số liệu. Trang vừa là công cụ, vừa giới thiệu đề tài.
- **Định hướng:** người dùng chọn phong cách trang chính thức của Arknights: Endfield (giáo viên đã đồng ý).
  Phong cách lấy từ trang đó gồm chữ, bảng màu, mật độ và một dấu ấn riêng. Bố cục và nút điều khiển vẫn là thành phần web quen thuộc.
- **Tóm tắt lựa chọn:** thiết kế lại · trang sản phẩm có bàn phân tích làm trung tâm · điểm neo là ảnh và mặt nạ thật ·
  nền giấy, chữ mực, vàng hệ thống · tương tác chính xác, tức thì · dấu ấn: vạch quét khi mô hình chạy và khung góc chữ L.
- **Ảnh nhân vật:** chỉ có ảnh Si (nhân vật mới nhất) ở đầu trang, đóng vai trò trang trí. Ảnh này không đi qua mô hình,
  không có trong thư viện ảnh mẫu và không dùng để đánh giá.

## Màu (`:root` trong `styles.css`)

| Token | Giá trị | Vai trò |
|---|---|---|
| `--paper` / `--panel` | `#efefeb` / `#ffffff` | nền trang / mặt làm việc |
| `--ink`, `--ink-2`, `--ink-3` | `#141516`, `#45464a`, `#5f6064` | chữ chính, chữ phụ (≈ 8:1), chú thích (≈ 5,5:1) |
| `--smoke` | `#151618` | dải số liệu, phần giới thiệu mô hình |
| `--action` | `#ffe500` | vàng hệ thống: nút chính, thanh tiến độ, mục đang chọn, lớp phủ mặc định |
| `--notify` | `#ff7d1a` | khung góc của ảnh đang chọn trong thư viện |
| `--data` / `--data-2` | `#2a84b4` / `#5fb1df` | thanh số lượng (tham số, độ trễ) |
| xanh lá / đỏ / xanh dương | `#13cf70` / `#d9302c` / `#2a84b4` | chế độ so với nhãn: đúng / thừa / thiếu (luôn kèm chữ) |

## Chữ

- **Saira** (biến thiên độ đậm và độ rộng): tiêu đề, số liệu, chữ nền `// LR-ASPP`.
- **Be Vietnam Pro** 400/500/600: mọi chữ còn lại. Chỉ dùng hai họ font.
- Cả hai được đóng gói trong `assets/fonts/` (bảng mã latin, latin-ext, vietnamese; giấy phép OFL đi kèm).
- Cỡ chữ chính: 13 / 14 / 16 / 18 / 22 px; tiêu đề mục 30–52 px; tiêu đề đầu trang 48–96 px.
- Tiêu đề lớn dùng `line-height` 1,12 để dấu nặng của dòng trên không chạm dấu thanh của dòng dưới.

## Hình khối và trạng thái

- **Viên thuốc:** nút chính (vàng, có chấm tròn chứa biểu tượng) và nhóm lựa chọn (chế độ xem, nhóm ảnh mẫu).
  Nhóm lựa chọn dựng trên radio gốc nên dùng được bằng bàn phím.
- **Góc cắt:** khung kết quả, ô sơ đồ mô hình.
- **Khung góc chữ L:**
  - quanh ảnh đang chọn trong thư viện;
  - quanh vùng thả ảnh.
- **Dấu chọn:**
  - Hàng của mô hình đề xuất trong bảng được đảo màu để làm nổi bật, không dùng hiệu ứng phát sáng.
  - Mục đang xem trên thanh bên trái có vạch đen ở mép trái và biểu tượng nằm trên nền vàng.
- **Đang chạy:** vạch quét chạy lên xuống trên khung kết quả, rồi ảnh mới lộ dần từ trên xuống.
- **Lỗi:** thông báo nói rõ nguyên nhân, có nút đóng để giữ kết quả trước. Nút "Thử lại" chỉ hiện với lỗi kết nối hoặc lỗi máy chủ.
- **Trống:** thiếu dữ liệu Penn-Fudan thì thư viện ghi rõ cách tải dữ liệu, còn khung kết quả mời người dùng tải ảnh lên.

## Chuyển động

Các chuyển động đều phục vụ trạng thái:

- dải vàng tiêu đề mở từ trái sang;
- vạch quét khi đang suy luận và ảnh kết quả lộ dần;
- số liệu đếm lên;
- thanh số liệu dài dần;
- chữ nền trôi theo thao tác cuộn.

Với `prefers-reduced-motion: reduce`, mọi trạng thái hiện ngay ở dạng cuối, không có chuyển động.

## Kiểm tra đã chạy

- `impeccable detect` và `taste-skill inspect` ở các độ rộng 1440 / 768 / 390, kết quả: 0 lỗi.
- Một số cảnh báo được giữ lại có chủ đích vì là đặc trưng của phong cách Endfield:
  - chữ nền `// LR-ASPP` có độ tương phản thấp và bị ảnh trang trí che một phần (lớp trang trí, `aria-hidden`);
  - nhãn nhỏ trên các ô số liệu;
  - khung góc vẽ bằng `linear-gradient` đơn sắc.
- Đã kiểm tra bằng Playwright:
  - không tràn ngang ở cả ba độ rộng;
  - bàn phím: mũi tên đổi chế độ xem, mũi tên chỉnh ngưỡng;
  - tải ảnh, ảnh hỏng, 4 chế độ xem;
  - không có lỗi JavaScript.

## Tài nguyên

- **Ảnh trang trí Si** (© Hypergryph / GRYPHLINE) lấy từ trang chính thức qua bản lưu GitHub `NordenGit/SomeEndfieldStuff`.
  - Chỉ dùng cho mục đích học tập, phi thương mại.
  - `scripts/make_web_assets.py` tải lại ảnh này và font.
- **Không dùng logo chính thức** của trò chơi. Biểu tượng `assets/mark.svg` (hai vạch vàng trên nền đen) là của đề tài.
