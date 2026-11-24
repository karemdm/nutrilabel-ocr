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
    for word in ("Sol", "Dos", "SOS", "sol"):
        assert parse_value(word) is None, word
    # OCR really reads 0 g as "og" / "Og" and 11 g as "llg": repaired when a unit follows
    assert [(parse_value(w).value, parse_value(w).unit) for w in ("og", "Og", "llg")] == [
        (0.0, "g"), (0.0, "g"), (11.0, "g")]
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


# ------------------------------------------------------------------ extractor geometry
def test_rotated_frames_round_trip_boxes_exactly():
    from nutrilabel.extraction.extractor import _rotate_box_back, _rotate_words

    ws = words((0, [(0, "Fat"), (300, "25g")]), (40, [(0, "Salt"), (300, "0.4g")]))
    for rot in (90, 270):
        rotated = _rotate_words(ws, rot)
        # the extent used to map back is the one of the *rotated-from* words, as in extract()
        back = [_rotate_box_back(r.bbox, rot, ws) for r in rotated]
        assert [b.as_list() for b in back] == [w.bbox.as_list() for w in ws], rot


def test_boxes_of_sideways_photo_are_reported_in_the_original_frame():
    upright = words(
        (40, [(300, "per"), (345, "100g")]),
        (80, [(0, "Fat"), (300, "25"), (330, "g")]),
        (120, [(0, "Protein"), (300, "6.4"), (350, "g")]),
        (160, [(0, "Salt"), (300, "0.45"), (360, "g")]),
    )
    w_max = max(w.bbox.x1 for w in upright)
    rotated = [Word(w.text, BBox(w_max - w.bbox.y1, w.bbox.x0, w_max - w.bbox.y0, w.bbox.x1))
               for w in upright]
    res = NutritionExtractor().extract(OCRResult(rotated, engine="test"))
    fat = res.nutrients["fat_100g"].bbox
    atoms = [w for w in rotated if w.text in ("25", "g") and abs(w.bbox.x0 - (w_max - 100)) < 30]
    assert atoms, "test setup"
    union = atoms[0].bbox.union(atoms[1].bbox)
    assert fat.as_list() == union.as_list()


# ------------------------------------------------------------------ layout helpers
def test_split_words_interpolates_boxes_and_splits_glued_values():
    from nutrilabel.extraction.layout import split_words

    atoms = split_words([Word("449kcal562kJ", BBox(0, 0, 130, 10)),
                         Word("Energia:1840", BBox(0, 20, 120, 30)),
                         Word("1873 kJ / 449 kcal", BBox(0, 40, 180, 50))])
    assert [a.text for a in atoms] == [
        "449kcal", "562kJ", "Energia", "1840", "1873", "kJ", "449", "kcal"]
    first = atoms[0]
    assert first.bbox.x0 == 0 and first.bbox.x1 == pytest.approx(130 * 7 / 12)
    assert all(a.bbox.y0 in (0, 20, 40) for a in atoms)


def test_group_lines_orders_reading_order_and_separates_close_rows():
    from nutrilabel.extraction.layout import group_lines

    ws = [Word("b", BBox(100, 2, 120, 22)), Word("a", BBox(0, 0, 20, 20)),
          Word("d", BBox(100, 32, 120, 52)), Word("c", BBox(0, 30, 20, 50))]
    lines = group_lines(ws)
    assert [[a.text for a in ln.atoms] for ln in lines] == [["a", "b"], ["c", "d"]]


# ------------------------------------------------------------------ sanity checks
def _res(**vals):
    from nutrilabel.types import ExtractionResult, NutrientValue

    return ExtractionResult(nutrients={
        k: NutrientValue(k, v, "g", f"{v:g}") for k, v in vals.items()})


def test_validation_report_only_mode_does_not_change_values():
    from nutrilabel.extraction.validation import check

    res = check(_res(fat_100g=12.5, saturated_fat_100g=95.0), repair=False)
    assert res.nutrients["saturated_fat_100g"].value == 95.0
    assert any("greater than" in w for w in res.warnings)


def test_validation_over_100_g_is_repaired_and_serving_basis_is_not_capped():
    from nutrilabel.extraction.validation import check

    res = check(_res(proteins_100g=640.0, proteins_serving=190.0))
    assert res.nutrients["proteins_100g"].value == 64.0
    assert res.nutrients["proteins_serving"].value == 190.0


def test_validation_ignores_milligram_values():
    from nutrilabel.extraction.validation import check
    from nutrilabel.types import ExtractionResult, NutrientValue

    res = ExtractionResult(nutrients={
        "sodium_100g": NutrientValue("sodium_100g", 450, "mg", "450 mg")})
    assert check(res).warnings == []


# ------------------------------------------------------------------ metrics
def test_gold_from_bio_handles_stray_i_tags_and_duplicates():
    from nutrilabel.evaluation import gold_from_bio

    tokens = ["3", ",", "5", "g", "9", "g", "12", "g"]
    labels = ["I-FAT_100G", "I-FAT_100G", "I-FAT_100G", "I-FAT_100G", "O", "B-FAT_100G",
              "B-SUGARS_100G", "I-SUGARS_100G"]
    gold = gold_from_bio(tokens, labels)
    assert gold["fat_100g"].value == 3.5 and gold["fat_100g"].unit == "g"  # first span wins
    assert "sugars_100g" in gold


def test_unit_normalisation_in_scoring_and_recall_counts():
    from nutrilabel.evaluation import GoldField, Report, score_document, values_match

    assert values_match("sodium_100g", 450, "mg", GoldField("sodium_100g", 0.45, "g", "0.45g"))
    assert not values_match("fat_100g", 3.0, "g", GoldField("fat_100g", 3.5, "g", "3.5g"))
    gold = {"fat_100g": GoldField("fat_100g", 3.5, "g", "3.5g")}
    rep = Report()
    rep.add(score_document({"fat_100g": (3.5, "g")}, gold))
    rep.add(score_document({}, gold))
    rep.add_value_recall("Fat 3,5 g", gold)
    d = rep.to_dict()
    assert (d["tp"], d["fp"], d["fn"]) == (1, 0, 1)
    assert d["perfect_document_rate"] == 0.5 and d["ocr_value_recall"] == 1.0


def test_ui_refuses_decompression_bombs_before_decoding():
    import io

    from PIL import Image

    from nutrilabel.ui.server import MAX_PIXELS, analyse_image

    side = int(MAX_PIXELS ** 0.5) + 10
    buf = io.BytesIO()
    Image.new("L", (side, side)).save(buf, format="PNG")
    assert len(buf.getvalue()) < 5_000_000
    out = analyse_image(buf.getvalue(), "auto", "big.png")
    assert "too large" in out["error"] and out["name"] == "big.png"
    assert "error" in analyse_image(b"not an image", "auto", "x")


def test_snapshot_payload_cannot_close_the_script_element():
    from nutrilabel.ui import page_html

    evil = "</script><script>alert(1)</script><!-- x"
    html = page_html({"engine": "e", "items": [{"name": evil}], "active": 0})
    start = html.index("window.__PRELOADED__")
    block = html[start: html.index(";</script>", start)]
    assert "</" not in block and "<!--" not in block


# ------------------------------------------------------------------ column basis
def test_product_name_with_a_unit_noun_is_not_a_serving_header():
    """"Choco Bar" printed above a per-100 g table must not turn the column into per-serving."""
    table = [(40, [(300, "per"), (345, "100g")]),
             (80, [(0, "Fat"), (300, "25"), (330, "g")]),
             (120, [(0, "Protein"), (300, "6.4"), (350, "g")]),
             (160, [(0, "Salt"), (300, "0.45"), (360, "g")])]
    title = (0, [(280, "Choco"), (370, "Bar")])
    for rows in ([title, *table], [title, *table[1:]]):
        got = extract(words(*rows))
        assert set(got) == {"fat_100g", "proteins_100g", "salt_100g"}, got


def test_per_unit_noun_headers_still_mean_serving():
    for header in ([(300, "per"), (345, "bar"), (400, "(40g)")],
                   [(300, "Per"), (345, "1"), (365, "slice")],
                   [(300, "pour"), (360, "1"), (380, "biscuit")]):
        got = extract(words((40, header), (80, [(0, "Fat"), (300, "5"), (330, "g")]),
                            (120, [(0, "Protein"), (300, "6.4"), (350, "g")])))
        assert set(got) == {"fat_serving", "proteins_serving"}, (header, got)


def test_unitless_sodium_over_100_is_not_repaired_but_grams_are():
    from nutrilabel.extraction.validation import check
    from nutrilabel.types import ExtractionResult, NutrientValue

    res = ExtractionResult(nutrients={"sodium_100g": NutrientValue("sodium_100g", 450, None, "450")})
    assert check(res).nutrients["sodium_100g"].value == 450 and not res.warnings
    res = ExtractionResult(nutrients={"sodium_100g": NutrientValue("sodium_100g", 450, "g", "450 g")})
    assert check(res).nutrients["sodium_100g"].value == 45


def test_cli_annotation_failure_is_logged_and_the_folder_run_continues(tmp_path, monkeypatch, capsys):
    from PIL import Image

    import nutrilabel.imaging.viz as viz
    import nutrilabel.pipeline as pipeline
    from nutrilabel.cli import main

    for n in ("a", "b"):
        Image.new("RGB", (500, 500), "white").save(tmp_path / f"{n}.png")
    monkeypatch.setattr(pipeline, "get_engine", lambda name, **kw: ScriptedEngine({(500, 500): TABLE}))
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise OSError("disk full")

    monkeypatch.setattr(viz, "draw_result", boom)
    code = main(["read", str(tmp_path), "--out-dir", str(tmp_path / "out"), "--csv",
                 str(tmp_path / "r.csv"), "-q"])
    err = capsys.readouterr().err
    assert len(calls) == 2 and err.count("cannot write") == 2
    assert code == 1
    assert (tmp_path / "r.csv").read_text(encoding="utf-8").count("\n") >= 3  # header + both rows


def test_quantity_before_a_unit_noun_is_a_serving_cue():
    for header in ([(300, "Per"), (345, "1/2"), (390, "cup"), (440, "(110g)")],
                   [(300, "2"), (320, "slices")]):
        got = extract(words((40, header), (80, [(0, "Fat"), (300, "5"), (330, "g")]),
                            (120, [(0, "Protein"), (300, "6.4"), (350, "g")])))
        assert set(got) == {"fat_serving", "proteins_serving"}, (header, got)


def test_lone_zero_lookalikes_are_zeros_but_lone_i_and_l_are_not_numbers():
    assert parse_value("D").value == 0.0 and parse_value("o").value == 0.0
    assert parse_value("O").value == 0.0
    assert parse_value("I") is None and parse_value("l") is None and parse_value("S") is None


def test_bare_energy_with_thousands_dot_is_read_as_thousands():
    ws = words(
        (0, [(300, "per"), (345, "100g")]),
        (40, [(0, "Energy"), (300, "1.458"), (400, "344kcal")]),
        (80, [(0, "Fat"), (300, "2"), (330, "g")]),
        (120, [(0, "Protein"), (300, "12"), (340, "g")]),
    )
    assert extract(ws)["energy_kj_100g"] == 1458
