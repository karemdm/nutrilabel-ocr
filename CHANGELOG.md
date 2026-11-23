# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `ultralytics` engine: the Ultralytics OCR solution (YOLO26 text detector + PP-OCRv6 recogniser), with detector size selectable as `ultralytics:n|s|m|l|x`, a new `ultralytics` extra and tests. Benchmark on the full test split (199 photos), `ultralytics:s`: F1 0.753, precision 0.786, recall 0.723, median OCR time 119.0 s per image (RapidOCR: F1 0.738, precision 0.866, recall 0.643, 5.7 s). On the 10 worst images as first recorded, `ultralytics:x` raised the mean F1 from 0.041 to 0.104 (0.341 to 0.404 once the column fix below is applied to both). `engine="auto"` keeps RapidOCR ahead of it: `ultralytics` is optional, AGPL-3.0 and much slower.

### Fixed

- Column basis: a single value column under a header that names both bases ("Per 100 g (1 serving)", or "Per 100ml" stacked over "Serving*") now takes the first basis named instead of the nearest cue, and a "Serving size: ... (100g)" line no longer counts its 100 g as a column header (its serving wording still does). Re-scored from cached OCR on the 199-image test split: F1 `ultralytics:s` 0.742 to 0.753, `rapidocr` 0.730 to 0.738, `docTR` 0.701 to 0.713, `easyocr` 0.543 to 0.547, reference tokens 0.836 to 0.848. Images idx 48, 51 and 53 go from 0 to a perfect or near-perfect score; no image got worse.

## [0.1.0] - 2026-11-11

### Added

- Layout-aware nutrient extractor for EU and US nutrition facts tables, supporting rotated and
  horizontal layouts, 10 nutrients, and both per-100g and per-serving values.
- Six classic OCR engine adapters (PaddleOCR, RapidOCR, Surya, docTR, EasyOCR, Tesseract) behind one `engine=` parameter.
- Benchmark on the Open Food Facts nutrient dataset.
- Command-line interface (`nutrilabel`).
- Local web interface (`nutrilabel ui`): open one image or a whole folder, review annotated results, export CSV/JSON.
- Folder mode in the CLI (`nutrilabel read photos/ --csv results.csv --out-dir annotated/`).
- Vision-language OCR engines: PaddleOCR-VL, olmOCR-2, GLM-OCR, Chandra, Nanonets-OCR2, DeepSeek-OCR-2, Qwen2.5-VL, plus any local OpenAI-compatible server (Ollama, vLLM).
- Nutritional sanity checks that repair lost decimal separators.
- Brazilian (ANVISA) tables: *Quantidade por porção*, *%VD* column, *Gorduras saturadas/trans*.
- Web interface: per-engine results, "Run <engine>" button, cross-engine comparison, original photo shown on errors.
- Bundled DejaVu Sans font so rendered labels and tests are identical on every OS.
- Windows helpers: `scripts/run_all.bat` and `scripts/publish.bat`; PaddleOCR oneDNN workaround and model fallbacks.
- Docker image.

[0.1.0]: https://github.com/karemdm/nutrilabel-ocr/releases/tag/v0.1.0
