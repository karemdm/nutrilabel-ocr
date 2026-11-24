# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `ultralytics` engine: the Ultralytics OCR solution (YOLO26 text detector + PP-OCRv6 recogniser), with detector size selectable as `ultralytics:n|s|m|l|x`, a new `ultralytics` extra and tests. Benchmark on the full test split (199 photos), `ultralytics:s`: F1 0.753, precision 0.786, recall 0.723, median OCR time 119.0 s per image (RapidOCR: F1 0.738, precision 0.866, recall 0.643, 5.7 s). On the 10 worst images as first recorded, `ultralytics:x` raised the mean F1 from 0.041 to 0.104 (0.341 to 0.404 once the column fix below is applied to both). `engine="auto"` keeps RapidOCR ahead of it: `ultralytics` is optional, AGPL-3.0 and much slower.

### Changed

- Benchmark re-scored from cached OCR after the QA fixes (no OCR re-run): F1 reference 0.848 (unchanged), `ultralytics:s` 0.753 to 0.770, `rapidocr` 0.738 to 0.742, `docTR` 0.713 to 0.730, `easyocr` 0.547 to 0.549; perfect labels 21.6 to 22.1 %, 18.6 to 19.1 %, 19.1 to 20.1 %, 6.0 to 6.0 %. Hard-image mean (10 worst of `ultralytics:s`, current extractor): 0.341 to 0.441 for `s`, 0.404 to 0.506 for `x`. Metric definitions and gold normalisation changed, see docs/benchmark.md ("Metric definitions changed").
- Gold normalisation: energy annotations with a thousands dot and no unit (2.757 -> 2757), leading-dot decimals glued to words or dots, four decimals.

### Fixed

- Parsing: lowercase `og` / `Og` and `llg` (OCR for 0 g, 11 g) and lone `D`, `O`, `o` (zeros) are still repaired; only words and lone `I`, `l`, `S` are no longer read as numbers. "Traces" as a whole word is not a value (only "tr").
- Column basis: a quantity before a unit noun ("1/2 cup", "2 slices") is a serving cue.
- Energy cells printed as a bare number with a thousands dot (`1.458`) read as 1458.
- CLI: a failure while drawing or saving an annotated PNG is logged and the run continues with the next image (exit status 1 at the end) instead of aborting the folder.
- Removed the unused `HEADER_PCT` pattern.
- Parsing: "tr" / "trace(s)" (and a few translations) are read as 0 with qualifier `<`; values with four decimals such as `<0,0001` are read and keep their qualifier; ranges like `0.5-1` still give no value (documented).
- Sanity checks: a unit-less sodium value above 100 is no longer "repaired" to grams (it is most likely mg); this also applies to the benchmark gold values.
- Metrics: new `ocr_value_recall_strict` (gold number found with a compatible unit or right after the nutrient's name); the lenient `ocr_value_recall` is kept for comparison.
- Metrics: documents with empty gold and empty prediction are no longer counted as perfect; the perfect-label rate is over scorable documents and `empty_documents` is reported in `summary.json` and the results table.
- Benchmark: cached OCR files now store the split, `--max-side` and engine options and are validated on read (a mismatch is a cache miss; old files without metadata are accepted with a one-time warning).
- Parsing: words such as `Sol` or `log` were read as the numbers 501 and 10 g by the OCR digit fixes, and `1O3kJ` (capital J) was not repaired; letter-only tokens are now converted only when they are capital `O`s (zeros), and the unit match ignores case.
- Parsing: a number and its unit printed as two words (`1.873` `kJ`) kept the thousands dot and became 1.873 kJ; it is now parsed together with the unit (1873 kJ).
- Column basis: unit nouns (`bar`, `slice`, `cup`, ...) count as "per serving" cues only after `per` / `1`; a product name such as "Choco Bar" above a per-100 g table no longer turns it into a per-serving table.
- Markdown/HTML input: `<0.5 g` cells were stripped as if they were HTML tags when a `>` followed on the same line.
- CLI: an unknown or missing engine exits with status 2 and a one-line message instead of a traceback; `--lang "en, fr"` is accepted.
- `NutritionReader`: `ocr.elapsed_s` now includes the time of discarded rotation retries.
- Web interface: requests with a non-loopback `Host` header are refused while bound to a loopback address (DNS rebinding), images over 80 megapixels are refused before decoding, `<!--` is escaped in snapshot payloads.
- Engines: adapters accept numpy arrays in PaddleOCR 3.x / RapidOCR outputs; a `NONE` answer wrapped in quotes or a code fence is recognised.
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
