"""Regression tests from the QA review (synthetic words and boxes only, no OCR engine)."""

from __future__ import annotations

import numpy as np
import pytest

from nutrilabel import NutritionExtractor, NutritionReader
from nutrilabel.engines import OCREngine
from nutrilabel.extraction.parsing import parse_value
from nutrilabel.types import BBox, OCRResult, Word

CHAR_W, LINE_H = 12, 20


def words(*rows):
    out = []
    for y, cells in rows:
        for x, text in cells:
            out.append(Word(text, BBox(x, y, x + CHAR_W * len(text), y + LINE_H)))
    return out


def extract(ws):
    return NutritionExtractor().extract(OCRResult(ws, engine="test")).as_simple_dict()


# ------------------------------------------------------------------ parsing
def test_ocr_digit_fix_is_case_insensitive_for_the_unit():
    v = parse_value("1O3kJ")
    assert v is not None and (v.value, v.unit) == (103.0, "kJ")


def test_ordinary_words_are_not_read_as_numbers():
    for word in ("Sol", "log", "og", "Dos", "SOS"):
        assert parse_value(word) is None, word
    assert parse_value("Og").value == 0.0
    assert parse_value("O").value == 0.0


def test_thousands_dot_survives_a_separate_unit_word():
    ws = words(
        (0, [(0, "per"), (60, "100g")]),
        (40, [(0, "Energy"), (200, "1.873"), (260, "kJ"), (330, "448"), (380, "kcal")]),
        (80, [(0, "Fat"), (200, "25"), (230, "g")]),
        (120, [(0, "Protein"), (200, "6.4"), (250, "g")]),
    )
    got = extract(ws)
    assert got["energy_kj_100g"] == 1873
    assert got["energy_kcal_100g"] == 448


# ------------------------------------------------------------------ markup
def test_less_than_values_in_markdown_are_not_stripped_as_tags():
    from nutrilabel.extraction.markup import text_to_words

    text = "| Nutrient | per 100 g |\n|---|---|\n| Fat | 3 g |\n| Sugars | <0.5 g | > x |\n"
    toks = [w.text for w in text_to_words(text)]
    assert "<0.5" in toks
    html = "<table><tr><td>Salt</td><td>&lt;0.01 g</td></tr><tr><td>b</td><td><b>1</b></td></tr></table>"
    toks = [w.text for w in text_to_words(html)]
    assert "<0.01" in toks and "1" in toks


# ------------------------------------------------------------------ CLI
def test_cli_unknown_or_missing_engine_exits_2_without_traceback(tmp_path, capsys):
    from nutrilabel.cli import main

    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    assert main(["read", str(img), "--engine", "no-such-engine"]) == 2
    assert "Unknown engine" in capsys.readouterr().err


# ------------------------------------------------------------------ pipeline geometry
class ScriptedEngine(OCREngine):
    """Stand-in for an OCR engine: returns scripted words per image shape, no OCR at all."""

    name = "scripted"

    def __init__(self, by_shape):
        super().__init__()
        self.by_shape = by_shape
        self.calls = []

    @classmethod
    def _check_import(cls):
        pass

    def _run(self, image):  # pragma: no cover - read() is overridden
        raise NotImplementedError

    def read(self, image):
        self.calls.append(image.shape[:2])
        return OCRResult(list(self.by_shape.get(image.shape[:2], [])), engine=self.name,
                         width=image.shape[1], height=image.shape[0], elapsed_s=1.0)


TABLE = words(
    (40, [(300, "per"), (345, "100g")]),
    (80, [(0, "Fat"), (300, "3,5"), (340, "g")]),
    (120, [(0, "Protein"), (300, "1,5"), (340, "g")]),
    (160, [(0, "Salt"), (300, "0,5"), (340, "g")]),
)
# "3,5 g" spans x 300..352, y 80..100 in the frame where the table is upright
FAT_VALUE = (300, 80, 340 + CHAR_W, 100)


def test_boxes_are_reported_in_original_pixels_after_downscaling():
    img = np.zeros((600, 800, 3), dtype=np.uint8)  # 800 x 600
    scaled = [Word(w.text, w.bbox.scale(0.5, 0.5)) for w in TABLE]  # what a 400 px image shows
    res = NutritionReader(engine=ScriptedEngine({(300, 400): scaled}), max_side=400).read(img)
    b = res.nutrients["fat_100g"].bbox
    assert (b.x0, b.y0, b.x1, b.y1) == pytest.approx(FAT_VALUE)
    assert (res.ocr.width, res.ocr.height) == (800, 600)


def test_rotation_retry_maps_boxes_back_to_the_original_frame_and_sums_time():
    w, h = 800, 600
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # readable only in the image rotated 90 degrees counter-clockwise (800 x 600 -> 600 x 800)
    engine = ScriptedEngine({(800, 600): TABLE})
    res = NutritionReader(engine=engine).read(img)
    assert engine.calls == [(600, 800), (800, 600)]
    assert res.as_simple_dict() == {"fat_100g": 3.5, "proteins_100g": 1.5, "salt_100g": 0.5}
    assert "image rotated by 90 degrees" in res.warnings
    assert res.ocr.elapsed_s == 2.0
    # a point (x', y') of the rotated image is (w - y', x') in the original image
    x0, y0, x1, y1 = FAT_VALUE
    b = res.nutrients["fat_100g"].bbox
    assert (b.x0, b.y0, b.x1, b.y1) == pytest.approx((w - y1, x0, w - y0, x1))


def test_elapsed_time_counts_discarded_rotation_retries():
    engine = ScriptedEngine({})
    res = NutritionReader(engine=engine).read(np.zeros((500, 700, 3), dtype=np.uint8))
    assert len(engine.calls) == 4  # original, then 90, 270 and 180 degrees
    assert res.ocr.elapsed_s == 4.0


# ------------------------------------------------------------------ web server hardening
def _http(port, method, path, headers=None, body=b""):
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        r = conn.getresponse()
        return r.status, r.read()
    finally:
        conn.close()


@pytest.fixture()
def ui_server():
    import threading
    from http.server import ThreadingHTTPServer

    from nutrilabel.ui.server import _Handler

    handler = type("H", (_Handler,), {"loopback_only": True})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def test_server_refuses_foreign_host_header_dns_rebinding(ui_server):
    assert _http(ui_server, "GET", "/", {"Host": f"127.0.0.1:{ui_server}"})[0] == 200
    assert _http(ui_server, "GET", "/", {"Host": f"localhost:{ui_server}"})[0] == 200
    assert _http(ui_server, "GET", "/", {"Host": f"evil.example:{ui_server}"})[0] == 403
    status, _ = _http(ui_server, "POST", "/api/read", {"Host": "evil.example", "Origin": "http://evil.example"},
                      b"x")
    assert status == 403


def test_server_refuses_cross_origin_uploads_and_oversized_bodies(ui_server):
    host = {"Host": f"127.0.0.1:{ui_server}"}
    status, _ = _http(ui_server, "POST", "/api/read", {**host, "Origin": "http://evil.example"}, b"x")
    assert status == 403
    status, _ = _http(ui_server, "POST", "/api/read", {**host, "Origin": "null"}, b"x")
    assert status == 403
    status, _ = _http(ui_server, "POST", "/api/read", {**host, "Content-Length": "0"})
    assert status == 413
    status, _ = _http(ui_server, "GET", "/../../etc/passwd", host)
    assert status == 404


# ------------------------------------------------------------------ engine adapters
def test_vlm_none_answer_variants():
    from nutrilabel.engines.vlm import is_none_answer

    for t in ("NONE", " none ", "None.", "'NONE'", "```\nNONE\n```", "**NONE**"):
        assert is_none_answer(t), t
    assert not is_none_answer("| Fat | 3 g |")
    assert not is_none_answer("None of the above 3 g")


def test_adapters_accept_numpy_arrays_for_scores_and_texts():
    from nutrilabel.engines.classic import paddle_v3_to_words, rapidocr_to_words

    page = {"rec_texts": np.array(["Fat", "3 g"]), "rec_scores": np.array([0.9, 0.8]),
            "rec_polys": np.array([[[0, 0], [30, 0], [30, 10], [0, 10]],
                                   [[40, 0], [70, 0], [70, 10], [40, 10]]])}
    out = paddle_v3_to_words([page])
    assert [w.text for w in out] == ["Fat", "3 g"] and out[1].bbox.x0 == 40

    class Out:
        boxes = np.array([[[0, 0], [30, 0], [30, 10], [0, 10]]])
        txts = np.array(["Fat"])
        scores = np.array([0.9])

    assert [w.text for w in rapidocr_to_words(Out())] == ["Fat"]
