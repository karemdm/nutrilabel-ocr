"""OCR cache metadata: split, max_side and engine options are validated on read."""

import json
from types import SimpleNamespace

import numpy as np
from benchmark.run import _ocr_cached
from PIL import Image

from nutrilabel.engines.base import OCREngine
from nutrilabel.types import BBox, Word


class Counting(OCREngine):
    name = "counting"

    def __init__(self, psm=11):
        super().__init__()
        self.psm = psm
        self.runs = 0

    @classmethod
    def _check_import(cls):
        pass

    def _run(self, image):
        self.runs += 1
        return [Word("Fat", BBox(0, 0, 10, 10))]


def _sample():
    return SimpleNamespace(idx=3, image=Image.fromarray(np.zeros((500, 600, 3), dtype=np.uint8)))


def test_cache_hit_then_miss_on_other_split_max_side_or_options(tmp_path):
    e = Counting()
    s = _sample()
    _ocr_cached("counting", e, s, tmp_path, 1600, "test")
    _ocr_cached("counting", e, s, tmp_path, 1600, "test")
    assert e.runs == 1
    _ocr_cached("counting", e, s, tmp_path, 1600, "train")
    assert e.runs == 2
    _ocr_cached("counting", e, s, tmp_path, 800, "train")
    assert e.runs == 3
    e2 = Counting(psm=6)
    _ocr_cached("counting", e2, s, tmp_path, 800, "train")
    assert e2.runs == 1


def test_old_cache_files_without_metadata_are_accepted_with_one_warning(tmp_path, capsys):
    import benchmark.run as run

    run._WARNED_NO_META = False
    d = tmp_path / "counting"
    d.mkdir()
    old = {"engine": "counting", "width": 1, "height": 1, "elapsed_s": 1.0,
           "words": [{"text": "Old", "bbox": [0, 0, 1, 1], "confidence": 1.0}]}
    for idx in (3, 4):
        (d / f"{idx:05d}.json").write_text(json.dumps(old))
    e = Counting()
    s = _sample()
    assert _ocr_cached("counting", e, s, tmp_path, 1600).words[0].text == "Old"
    s.idx = 4
    assert _ocr_cached("counting", e, s, tmp_path, 1600).words[0].text == "Old"
    assert e.runs == 0
    assert capsys.readouterr().err.count("without metadata") == 1


def test_report_table_mentions_empty_documents():
    from benchmark.report import _table

    row = {"engine": "x", "f1": 0.5, "precision": 0.5, "recall": 0.5, "perfect_document_rate": 0.1,
           "ocr_value_recall": 0.5, "documents": 10, "empty_documents": 2}
    assert "not counted as perfect" in _table({"x": row})
