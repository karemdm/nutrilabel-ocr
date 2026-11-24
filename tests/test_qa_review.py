"""Regression tests from the QA review (synthetic words and boxes only, no OCR engine)."""

from __future__ import annotations

from nutrilabel import NutritionExtractor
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
