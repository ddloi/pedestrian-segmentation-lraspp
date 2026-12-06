"""Tải và kiểm tra tính toàn vẹn bộ dữ liệu Penn-Fudan Pedestrian.

Lưu ý bản quyền: Bộ dữ liệu Penn-Fudan thuộc quyền sở hữu của các tác giả gốc
(L. Wang, J. Shi, G. Song, I. Shen, 2007) và không được phép phân phối lại trong repo.
Script này chỉ tải trực tiếp từ nguồn chính thức (hoặc bản sao dự phòng) về thư mục
`data/PennFudanPed/` (đã nằm trong `.gitignore`) và kiểm tra mã băm SHA-256.

Cách dùng:
    python scripts/download_pennfudan.py
    python scripts/download_pennfudan.py --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

OFFICIAL_URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
MIRROR_GIT = "https://github.com/swallan/PennFudanPed.git"

# SHA-256 manifest trên toàn bộ 340 tệp PNG (170 ảnh PNGImages + 170 mặt nạ PedMasks),
# tính theo thứ tự đường dẫn tương đối POSIX (độc lập hệ điều hành và bỏ qua khác biệt CRLF/LF).
EXPECTED_PNG_MANIFEST_SHA256 = "d6780c519bf75529010db330d1feb27900d7d9e92967445237fa5a0d4e993d6f"
EXPECTED_IMAGE_COUNT = 170
EXPECTED_MASK_COUNT = 170
EXPECTED_ANNOTATION_COUNT = 170


def sha256_file(path: Path) -> str:
    """Tính mã băm SHA-256 của một tệp theo từng khối 64 KiB."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_png_manifest_sha256(dataset_dir: Path) -> tuple[str, int, int]:
    """Tính SHA-256 gộp trên toàn bộ PNGImages/*.png và PedMasks/*.png theo thứ tự POSIX."""
    images = list((dataset_dir / "PNGImages").glob("*.png"))
    masks = list((dataset_dir / "PedMasks").glob("*.png"))
    all_pngs = sorted(images + masks, key=lambda p: p.relative_to(dataset_dir).as_posix())
    manifest = hashlib.sha256()
    for p in all_pngs:
        rel = p.relative_to(dataset_dir).as_posix()
        manifest.update(f"{rel}:{sha256_file(p)}\n".encode("utf-8"))
    return manifest.hexdigest(), len(images), len(masks)


def verify_dataset(dataset_dir: Path) -> str:
    """Kiểm tra số lượng tệp và mã băm SHA-256 manifest của thư mục PennFudanPed."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {dataset_dir}")

    digest, n_img, n_mask = compute_png_manifest_sha256(dataset_dir)
    n_ann = len(list((dataset_dir / "Annotation").glob("*.txt")))
    if n_img != EXPECTED_IMAGE_COUNT or n_mask != EXPECTED_MASK_COUNT or n_ann != EXPECTED_ANNOTATION_COUNT:
        raise ValueError(
            f"Số tệp không khớp (ảnh={n_img}/{EXPECTED_IMAGE_COUNT}, "
            f"mặt nạ={n_mask}/{EXPECTED_MASK_COUNT}, nhãn={n_ann}/{EXPECTED_ANNOTATION_COUNT})."
        )
    if digest != EXPECTED_PNG_MANIFEST_SHA256:
        raise ValueError(
            "Mã băm SHA-256 dữ liệu Penn-Fudan không khớp!\n"
            f"  Kỳ vọng: {EXPECTED_PNG_MANIFEST_SHA256}\n"
            f"  Thực tế: {digest}"
        )
    return digest


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Giải nén tệp zip an toàn, chặn lỗ hổng path traversal (Zip Slip)."""
    target_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            member_path = (target_root / member.filename).resolve()
            if member_path != target_root and target_root not in member_path.parents:
                raise ValueError(f"Đường dẫn không an toàn trong tệp nén: {member.filename}")
        zf.extractall(target_root)


def download_and_verify(dest_root: Path, zip_sha256: str | None = None, force: bool = False) -> Path:
    """Tải Penn-Fudan về `dest_root/PennFudanPed` và xác thực mã băm trước khi đưa vào dùng."""
    dataset_dir = dest_root / "PennFudanPed"
    if dataset_dir.exists() and not force:
        digest = verify_dataset(dataset_dir)
        print(f"Dữ liệu đã tồn tại và hợp lệ tại {dataset_dir} (SHA-256 manifest: {digest[:16]}...).")
        return dataset_dir

    dest_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pennfudan_") as tmp:
        tmp_path = Path(tmp)
        zpath = tmp_path / "PennFudanPed.zip"
        extracted = False

        try:
            print(f"Đang tải từ nguồn chính thức: {OFFICIAL_URL}")
            with urllib.request.urlopen(OFFICIAL_URL, timeout=60) as resp, zpath.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f)
        except Exception as exc:
            print(f"Không dùng được nguồn chính thức ({type(exc).__name__}: {exc}). Thử bản sao GitHub...")
            shutil.rmtree(tmp_path / "PennFudanPed", ignore_errors=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", MIRROR_GIT, str(tmp_path / "PennFudanPed")],
                check=True,
            )
            extracted = True
        else:
            if zip_sha256:
                actual_zip = sha256_file(zpath)
                if actual_zip.lower() != zip_sha256.lower():
                    raise ValueError(
                        f"Mã băm SHA-256 của tệp zip không khớp: {actual_zip} != {zip_sha256}"
                    )
            _safe_extract_zip(zpath, tmp_path)
            extracted = (tmp_path / "PennFudanPed").is_dir()

        staged_dir = tmp_path / "PennFudanPed"
        if not extracted or not staged_dir.is_dir():
            raise RuntimeError("Không giải nén được thư mục PennFudanPed.")

        digest = verify_dataset(staged_dir)
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        shutil.move(str(staged_dir), str(dataset_dir))
        print(f"Đã tải và xác thực thành công Penn-Fudan tại {dataset_dir} (SHA-256 manifest: {digest[:16]}...).")
        return dataset_dir


def main(argv: list[str] | None = None) -> int:
    default_data = Path(__file__).resolve().parent.parent / "data"
    parser = argparse.ArgumentParser(description="Tải và kiểm tra mã băm SHA-256 tập dữ liệu Penn-Fudan.")
    parser.add_argument("--data-dir", type=Path, default=default_data, help="Thư mục data/ đích")
    parser.add_argument("--verify-only", action="store_true", help="Chỉ kiểm tra dữ liệu đã có trên đĩa")
    parser.add_argument("--zip-sha256", default=None, help="SHA-256 tùy chọn cho tệp PennFudanPed.zip")
    parser.add_argument("--force", action="store_true", help="Tải lại kể cả khi thư mục dữ liệu đã tồn tại")
    args = parser.parse_args(argv)

    dataset_dir = args.data_dir / "PennFudanPed"
    if args.verify_only:
        digest = verify_dataset(dataset_dir)
        print(
            f"Hợp lệ: {EXPECTED_IMAGE_COUNT} ảnh, {EXPECTED_MASK_COUNT} mặt nạ, "
            f"{EXPECTED_ANNOTATION_COUNT} chú thích (SHA-256 manifest: {digest})."
        )
        return 0

    download_and_verify(args.data_dir, zip_sha256=args.zip_sha256, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
