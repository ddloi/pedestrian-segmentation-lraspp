"""Kiểm thử đơn vị cho tiền xử lý, hậu xử lý, suy luận ONNX và xác thực API web."""
from __future__ import annotations

import base64
import http.client
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

import numpy as np
from PIL import Image

import app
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


def _encode_data_url(img: Image.Image, fmt: str, mime: str | None = None) -> str:
    buf = io.BytesIO()
    img.save(buf, fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime_str = mime or f"image/{fmt.lower()}"
    return f"data:{mime_str};base64,{b64}"


class TestPreprocessingAndPostprocessing(unittest.TestCase):
    def test_to_rgb_composites_alpha_onto_white(self) -> None:
        rgba = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
        rgba.putpixel((2, 2), (255, 0, 0, 255))
        rgb = to_rgb(rgba)
        self.assertEqual(rgb.mode, "RGB")
        self.assertEqual(rgb.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(rgb.getpixel((2, 2)), (255, 0, 0))

    def test_to_rgb_applies_exif_orientation(self) -> None:
        img = Image.new("RGB", (6, 4), (10, 20, 30))
        exif = Image.Exif()
        exif[274] = 6  # Orientation 6: xoay 90 độ ngược chiều kim đồng hồ -> kích thước đổi 4x6
        buf = io.BytesIO()
        img.save(buf, "JPEG", exif=exif)
        buf.seek(0)
        with Image.open(buf) as reopened:
            rotated = to_rgb(reopened)
        self.assertEqual(rotated.size, (4, 6))

    def test_limit_image_side_preserves_small_and_shrinks_large(self) -> None:
        small = Image.new("RGB", (640, 480))
        self.assertEqual(limit_image_side(small, MAX_SIDE).size, (640, 480))

        large = Image.new("RGB", (2560, 1280))
        shrunk = limit_image_side(large, MAX_SIDE)
        self.assertEqual(shrunk.size, (1280, 640))

    def test_preprocess_shape_dtype_and_imagenet_normalization(self) -> None:
        black = Image.new("RGB", (100, 50), (0, 0, 0))
        x = preprocess(black)
        self.assertEqual(x.shape, (1, 3, IMG_SIZE, IMG_SIZE))
        self.assertEqual(x.dtype, np.float32)
        expected_zero = (-MEAN / STD).reshape(1, 3, 1, 1)
        np.testing.assert_allclose(x, np.broadcast_to(expected_zero, x.shape), atol=1e-6)

    def test_postprocessing_resize_uint8_threshold_and_iou(self) -> None:
        prob = np.array([[0.0, 0.5], [0.5001, 1.0]], dtype=np.float32)
        mask = prob_to_mask(prob, THRESHOLD)
        expected_mask = np.array([[False, False], [True, True]])
        np.testing.assert_array_equal(mask, expected_mask)

        u8 = prob_to_uint8(np.array([-0.1, 0.0, 0.5, 1.0, 1.2], dtype=np.float32))
        self.assertEqual(u8.dtype, np.uint8)
        np.testing.assert_array_equal(u8, np.array([0, 0, 128, 255, 255], dtype=np.uint8))

        resized = resize_prob(prob, (6, 4))
        self.assertEqual(resized.shape, (4, 6))
        self.assertEqual(resized.dtype, np.float32)

        gt = np.array([[False, True], [True, False]])
        self.assertAlmostEqual(compute_fg_iou(mask, gt), 1.0 / 3.0, places=6)
        empty = np.zeros((2, 2), dtype=bool)
        self.assertEqual(compute_fg_iou(empty, empty), 0.0)


class TestOnnxInferencePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.session = app.load_model()

    def test_onnx_output_shape_range_and_determinism(self) -> None:
        img = Image.new("RGB", (640, 480), (120, 140, 160))
        x = preprocess(img)
        p1 = run_onnx(self.session, x)
        p2 = run_onnx(self.session, x)

        self.assertEqual(p1.shape, (IMG_SIZE, IMG_SIZE))
        self.assertEqual(p1.dtype, np.float32)
        self.assertGreaterEqual(float(p1.min()), 0.0)
        self.assertLessEqual(float(p1.max()), 1.0)
        np.testing.assert_array_equal(p1, p2)

    def test_onnx_dynamic_shape_and_threshold_monotonicity(self) -> None:
        dyn = np.zeros((1, 3, 256, 320), dtype=np.float32)
        out = self.session.run(None, {"input": dyn})[0]
        self.assertEqual(out.shape, (1, 1, 256, 320))

        # Kiểm tra đơn điệu theo ngưỡng trên ảnh tổng hợp có tương phản người/nền
        arr = np.full((384, 384, 3), 230, dtype=np.uint8)
        arr[60:340, 140:240] = np.array([40, 45, 55], dtype=np.uint8)
        prob = run_onnx(self.session, preprocess(Image.fromarray(arr)))
        c_low = int(prob_to_mask(prob, 0.2).sum())
        c_mid = int(prob_to_mask(prob, 0.5).sum())
        c_high = int(prob_to_mask(prob, 0.8).sum())
        self.assertGreaterEqual(c_low, c_mid)
        self.assertGreaterEqual(c_mid, c_high)

    def test_pennfudan_sample_consistency_when_dataset_present(self) -> None:
        sample_img = app.DATA / "PNGImages" / "FudanPed00072.png"
        sample_mask = app.DATA / "PedMasks" / "FudanPed00072_mask.png"
        if not (sample_img.is_file() and sample_mask.is_file()):
            return
        with Image.open(sample_img) as im:
            x = preprocess(to_rgb(im))
        with Image.open(sample_mask) as m_im:
            gt = np.asarray(m_im.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)) > 0
        prob = run_onnx(self.session, x)
        iou = compute_fg_iou(prob_to_mask(prob, THRESHOLD), gt)
        self.assertGreater(iou, 0.80)


class TestUploadValidationAndHttpApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._prev_session = app.SESSION
        app.SESSION = app.load_model()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)
        app.SESSION = cls._prev_session

    def _post_json(self, payload: object) -> tuple[int, dict]:
        return self._post_raw(json.dumps(payload).encode("utf-8"))

    def _post_raw(self, raw_bytes: bytes, path: str = "/api/predict") -> tuple[int, dict]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=raw_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_get_index_and_path_traversal_blocked(self) -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("LR-ASPP", html)

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", "/../app.py")
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 404)
        finally:
            conn.close()

    def test_valid_png_jpeg_webp_uploads(self) -> None:
        img = Image.new("RGB", (64, 48), (120, 80, 60))
        for fmt, mime in [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")]:
            with self.subTest(fmt=fmt):
                status, data = self._post_json({"image": _encode_data_url(img, fmt, mime), "name": f"test.{fmt.lower()}"})
                self.assertEqual(status, 200)
                self.assertEqual((data["width"], data["height"]), (64, 48))
                self.assertTrue(data["prob"].startswith("data:image/png;base64,"))

    def test_rejects_unsupported_formats_with_415(self) -> None:
        gif_img = Image.new("RGB", (16, 16), (0, 128, 255))
        # Gửi GIF thực sự kể cả khi khai báo hoặc không khai báo header
        status1, d1 = self._post_json({"image": _encode_data_url(gif_img, "GIF", "image/gif")})
        self.assertEqual(status1, 415)
        self.assertIn("error", d1)

        status2, d2 = self._post_json({"image": _encode_data_url(gif_img, "GIF", "image/png")})
        self.assertEqual(status2, 415)
        self.assertIn("error", d2)

        svg_b64 = base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>").decode("ascii")
        status3, d3 = self._post_json({"image": f"data:image/svg+xml;base64,{svg_b64}"})
        self.assertEqual(status3, 415)
        self.assertIn("error", d3)

    def test_rejects_corrupt_invalid_and_empty_inputs_with_400(self) -> None:
        for payload in [
            b"not-json",
            json.dumps([]).encode("utf-8"),
            json.dumps({}).encode("utf-8"),
            json.dumps({"sample": "nonexistent_id"}).encode("utf-8"),
            json.dumps({"sample": 123}).encode("utf-8"),
            json.dumps({"image": "data:image/png;base64,!!!invalid-base64!!!"}).encode("utf-8"),
            json.dumps({"image": "data:image/png;base64," + base64.b64encode(b"not-a-png").decode("ascii")}).encode("utf-8"),
            json.dumps({"image": "data:image/png;base64,"}).encode("utf-8"),
        ]:
            status, data = self._post_raw(payload)
            self.assertEqual(status, 400)
            self.assertIn("error", data)

    def test_rejects_oversized_dimensions_and_decompression_bomb_with_400(self) -> None:
        bomb = Image.new("L", (9000, 9000), 0)
        status, data = self._post_json({"image": _encode_data_url(bomb, "PNG", "image/png")})
        self.assertEqual(status, 400)
        self.assertIn("vượt quá giới hạn", data["error"])

        small = Image.new("RGB", (16, 16), (10, 20, 30))
        with mock.patch.object(app.Image, "open", side_effect=Image.DecompressionBombError("bomb")):
            status2, data2 = self._post_json({"image": _encode_data_url(small, "PNG", "image/png")})
        self.assertEqual(status2, 400)
        self.assertIn("error", data2)

    def test_rejects_oversized_bytes_with_413(self) -> None:
        oversized = b"\x89PNG\r\n\x1a\n" + b"A" * (app.MAX_IMAGE_BYTES + 64)
        b64 = base64.b64encode(oversized).decode("ascii")
        status, data = self._post_json({"image": f"data:image/png;base64,{b64}"})
        self.assertEqual(status, 413)
        self.assertIn("15 MB", data["error"])

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.putrequest("POST", "/api/predict")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(app.MAX_BODY + 1))
            conn.endheaders()
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 413)
            self.assertIn("error", body)
        finally:
            conn.close()

    def test_rejects_bad_content_length_with_400(self) -> None:
        for bad_len in ("abc", "-5", "0"):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                conn.putrequest("POST", "/api/predict")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Content-Length", bad_len)
                conn.endheaders()
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 400)
                self.assertIn("error", body)
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
