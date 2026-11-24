# Benchmark

The benchmark runs every OCR engine end to end (photo, OCR, extractor) on real product photos and scores the extracted fields against human annotations. Code: `benchmark/run.py`, `benchmark/report.py`, `benchmark/data.py`; metrics: `src/nutrilabel/evaluation/metrics.py`.

## Dataset

- **Source:** [`openfoodfacts/nutrient-detection-layout`](https://huggingface.co/datasets/openfoodfacts/nutrient-detection-layout) on Hugging Face (`DATASET_ID` in `benchmark/data.py`).
- **Licence:** CC-BY-SA 3.0 (images and annotations), by Open Food Facts contributors.
- **Content:** about 3,000 real product photos from Open Food Facts. Splits: `train` 2,884 images, `test` 199 images. The benchmark uses `test` by default (`--split train` is available).
- **Annotations:** BIO token labels such as `B-FAT_100G` / `I-FAT_100G` over the dataset's own OCR tokens, which come from Google Cloud Vision, together with normalised 0-1000 token boxes.
- **Download:** the Hugging Face loader fetches about 650 MB on first use (comment in `iter_hf`).

## What is scored

Only keys in `SUPPORTED_KEYS` (`extraction/nutrients.py`) are scored: 10 nutrients in 2 bases, 20 fields.

| Nutrient | Keys |
|---|---|
| energy (kJ) | `energy_kj_100g`, `energy_kj_serving` |
| energy (kcal) | `energy_kcal_100g`, `energy_kcal_serving` |
| fat | `fat_100g`, `fat_serving` |
| saturated fat | `saturated_fat_100g`, `saturated_fat_serving` |
| carbohydrates | `carbohydrates_100g`, `carbohydrates_serving` |
| sugars | `sugars_100g`, `sugars_serving` |
| fibre | `fiber_100g`, `fiber_serving` |
| proteins | `proteins_100g`, `proteins_serving` |
| salt | `salt_100g`, `salt_serving` |
| sodium | `sodium_100g`, `sodium_serving` |

Annotated spans for other labels in the dataset are ignored. `gold_from_bio` turns each tagged span into one gold field (joined tokens, first number and unit via `first_number`); if a key is annotated twice, the first occurrence wins.

## Metrics

All definitions are as implemented in `evaluation/metrics.py`.

- **Field-level precision, recall and F1.** For each document, every predicted key is compared with the gold fields (`score_document`).
  - TP: the key is in gold and the value matches.
  - FP: the key is predicted but absent from gold, or present with a wrong value.
  - FN: a gold key that is not a TP (missed, or wrong value).
  - A wrong value therefore counts as one FP and one FN. Counts are summed over all documents (micro-average); precision = TP/(TP+FP), recall = TP/(TP+FN), F1 is their harmonic mean. Per-nutrient F1 uses the same counts grouped by nutrient (both bases together).
- **Numeric match** (`values_match`). Mass values are converted to grams (`mg` / 1000, `ug` / 1,000,000), so `390 mg` equals `0.39 g`. Two values match when `math.isclose(pred, gold, rel_tol=0.01, abs_tol=0.0051)`: within 1 % relative or 0.0051 absolute. Energy values are compared as given (kJ with kJ, kcal with kcal, by key). Units on mass values are not otherwise compared.
- **Perfect-label rate.** Share of scorable documents with no FP and no FN (`DocScore.perfect`). A document with no gold fields and no predictions has nothing to score: it is not perfect, it is left out of the denominator, and its count is reported as `empty_documents` in `summary.json` and under the results table. Summaries written before this change count such documents as perfect; re-score to update them.
- **OCR value recall** (`add_value_recall`). An OCR-only metric: for every gold field, is its numeric value present anywhere in the OCR text as a number (regex `\d{1,5}([.,]\d{1,3})?`, comma read as decimal point, `Og` read as `0g`, tolerance 1e-6)? It does not check position or label, so it estimates how much the OCR stage could at best deliver to the extractor; the strict variant is described under "What the benchmark does not do".
- **Latency** (`evaluate_engine`). OCR time per image (`OCRResult.elapsed_s`, which is the time spent in `engine.read`): median, and p90 as the value at index `int(0.9 * (n - 1))` of the sorted list. Cached results keep the stored time. Also recorded: `wall_time_s` for the whole run and `errors` (images where an exception occurred; they score as all gold fields missed).

## What the benchmark does not do

- **No pipeline-level rotation retry (known gap).** `evaluate_engine` runs `engine.read` once on the prepared image and gives the words to `NutritionExtractor`; the extractor's own sideways-text handling applies, but `NutritionReader`'s retry on the photo rotated by 90/270/180 degrees does not. Scores are therefore a slight underestimate of what the Python API or CLI gives on sideways photos. Closing the gap needs fresh OCR of the rotated images (the cache only holds the upright reading), so it is deliberately not done here.
- **Cache validation.** A cached OCR file lives at engine folder plus `idx`, and since this version also stores a `cache_meta` entry: the split, `--max-side` and the engine's public simple-typed options (languages, `psm`, `size`, ...; snapshotted when the engine is first used). On read a mismatch is a cache miss and the OCR is run again and overwrites the file. Files written before this version have no metadata: they are accepted as they are, with a one-time warning, because their settings cannot be verified (`train` and `test` both count `idx` from 0, so use separate `--out` directories if you mix splits with old caches). Engine variants such as `ultralytics:s` and `ultralytics:x` have separate folders.
- **Documents that failed** (`errors`) count all their gold fields as missed but are left out of the OCR value recall, which makes that figure slightly optimistic when `errors` is above 0 (it is 0 in the recorded runs).
- **Held-out test split.** The extractor was developed on the train split, but the column-basis fix described under "Hard-image comparison" was prompted by errors on test images, so the test split is no longer strictly unseen. Compare engines with each other on it; do not read the absolute numbers as a clean generalisation estimate.
- **OCR value recall has two versions.** `ocr_value_recall` (kept for comparison with older runs) is lenient: any number equal to the gold value anywhere in the OCR text counts, so small values such as `0` or `1` are found almost always. `ocr_value_recall_strict` (`value_in_text`) counts a gold value only when the number appears with a compatible unit (`390 mg` for 0.39 g; `kJ` for `energy_kj`, `kcal` for `energy_kcal`) or, without a unit, with the nutrient's name in the 60 characters before it in the OCR text. Both are in `summary.json`; the results table shows both. Summaries written before this change only have the lenient one.

## Metric definitions changed (re-scored with the QA changes)

The numbers in `summary.json`, `benchmark_results.md` and the README were re-scored from the cached OCR after these changes; nothing was re-run through an OCR engine. Compare them with figures from older versions of this document only with this in mind:

- **Perfect-label rate:** documents with no gold field and no prediction are no longer perfect; they are left out of the denominator and counted in `empty_documents` (0 in the recorded runs, so the figures did not move because of this).
- **OCR value recall:** the lenient definition is unchanged (`ocr_value_recall`); `ocr_value_recall_strict` is new (gold number with a compatible unit or right after the nutrient name). On the test split the strict figure is 2 to 8 points lower (reference 95.0 %, `ultralytics:s` 93.8 %, `rapidocr` 83.8 %, `docTR` 75.9 %, `easyocr` 45.4 %).
- **Gold normalisation:** (1) unit-less sodium above 100 is no longer repaired to grams (none of the 199 test annotations was affected); (2) energy annotations printed with a thousands dot and no unit (`2.757`, `1.767`, `1.458` for kJ or kcal) are read as 2757, 1767 and 1458 (idx 34, 133, 194; before, an engine reading the right value was scored wrong); (3) numbers glued to a word or to leader dots (`Energy.3048`, `.....1707 kJ`) are no longer read as `0.3048` and `0.1707` (idx 26, 101); (4) up to four decimals are read, so `0,0725 g` is 0.0725 and no longer 0.072 (idx 99).

Effect on the scores, per cause (documents whose result changed between the previous and the current version):

| Cause | Documents | Judgement |
|---|---|---|
| OCR digit fix no longer turns words and lone `I`, `l`, `S` into numbers (a lone `I` separator was read as the value 1) | about 25 docTR and `ultralytics:s` documents (e.g. idx 20, 23, 50, 61, 127, 137, 178, 182, 194) | correct: the real values are read instead; most of the F1 gain of docTR (0.713 to 0.730) and `ultralytics:s` (0.753 to 0.770) |
| Number and unit as two words keep the thousands dot (`1.767` + `kJ`), bare energy cells with a thousands dot | idx 34, 133, 194, 121 | correct once the gold has the same normalisation (see above); with the old gold they counted as errors |
| Unit nouns (`bar`, `slice`, `cup`, ...) count as serving cues only after `per` or a quantity | rapidocr idx 21, easyocr idx 14 | correct on idx 21 (the label is per 100 g); a first version required "per" or "1" and broke "Per 1/2 cup" (easyocr 14), fixed |
| Lowercase `og`/`Og` and `llg` still read as 0 g and 11 g; lone `D`, `O`, `o` still read as 0 | rapidocr 2, 22, 32, 38, 44, 78; docTR 22 | a first version dropped these and lost F1 on several documents (regression, fixed); the Danish word "og" can still be read as 0 g, as before |
| Four decimals | rapidocr idx 80 (`0.0529`, g read as 9, repaired to 0.052) | correct |
| `tr` is 0 with qualifier `<` | no document changes | whole words ("traces") are not read: a first version read "Traces eventuelles de lait" in allergen sentences as a value and broke idx 65 and 89 (regression, fixed) |
| Still worse | docTR idx 21 (-0.48: an ingredient block read as a table, the removed stray `I` values had made the first reading look better by accident); easyocr idx 42 (-0.01: `84O0kJ` from the "reference intake" footnote is now parsed, it was ignored because of the case-sensitive unit match) | not rule errors; the OCR text there is not a nutrition table |

## The `gcv` reference run

The `gcv` entry (`REFERENCE` in `run.py`) does not run any OCR. It feeds the dataset's own Google Cloud Vision tokens and boxes (`words_from_dataset`) to the extractor. Because the annotators labelled those tokens, OCR errors are almost absent, so this row measures the extractor and the annotation scheme in isolation: it is the ceiling the extractor reaches with near-perfect OCR, not the performance of a commercial service. Engine rows are expected to be below it. It has no latency (`null` in `summary.json`).

The reference tokens still contain some OCR slips (see the next section), which is why the gold values are normalised.

## Gold normalisation

The dataset's tokens inherit the slips of the reference OCR. Left uncorrected, an engine that reads the label correctly would be scored as wrong. `gold_from_bio` therefore applies two corrections to the gold values:

1. **`g` read as `9`.** A tagged token such as `0,49` (printed `0,4 g`) with no unit and a pattern `<number with decimals>9` is read as `0.4 g` (`_G_AS_9`). This mirrors the extractor's own `_repair_g_as_9`.
2. **Physical plausibility.** `_physically_plausible` runs the same `validation.check(repair=True)` as the extractor on the gold fields. A lost decimal separator (`42,9 g` tagged as `429`) gives an impossible value such as 429 g of fat per 100 g; it is corrected to 42.9 by the rules in `validation.py` (at most 100 g per 100 g, saturated fat at most fat, sugars at most carbohydrates).

Both corrections are applied to the reference, so the benchmark compares engines on the true label content rather than on the reference OCR's mistakes. The consequence is that the extractor and the gold share some logic; the `gcv` row is a consistency check of that logic as much as an independent measurement.

## Reproduce

Install the extra, then run from the repository root:

```bash
pip install -e '.[benchmark]'        # datasets, matplotlib
pip install -e '.[rapidocr]'          # plus any engine extras you want to compare
```

```bash
# every installed classic engine + the gcv reference, full test split
python -m benchmark.run

# quick check: two engines, 30 images
python -m benchmark.run --engines rapidocr,tesseract --limit 30

# vision-language models (GPU recommended)
python -m benchmark.run --engines paddleocr-vl,olmocr,glm-ocr

# every installed VLM engine
python -m benchmark.run --engines all-vlm

# offline: reference only, from a token dump (no images needed)
python -m benchmark.run --engines gcv --jsonl tests/fixtures/off_sample.jsonl

# tables and charts from the results
python -m benchmark.report
python -m benchmark.report --gallery 6      # plus annotated real examples and a GIF
```

`run.py` options:

| Option | Default | Meaning |
|---|---|---|
| `--engines` | `all` | Comma list of engine names (including `gcv`), or `all` (the `gcv` reference plus installed classic engines) or `all-vlm` (installed VLM engines) |
| `--split` | `test` | `train` or `test` |
| `--limit N` | none | Only the first N images |
| `--jsonl PATH` | none | Token-only dump instead of the Hugging Face dataset; only `gcv` can run on it |
| `--max-side` | `1600` | Longest image side fed to the OCR engine |
| `--out` | `benchmark/results` | Output directory |

OCR output is cached per engine and image under `benchmark/results/ocr/<engine>/<idx>.json` (`idx` zero-padded to five digits). For engine variants such as `ultralytics:s` the folder name uses `-` instead of `:` (`ultralytics-s`), because `:` is not valid in Windows paths; the same applies to `predictions.jsonl` and the `compare_*.json` file names. Re-running reads the cache, so extractor changes can be re-scored without repeating OCR; delete the folder to force fresh OCR (and fresh latency). Existing entries in `summary.json` for other engines are kept when you run a subset.

`report.py` options: `--results` (default `benchmark/results`), `--docs` (default `docs`), `--gallery N`, `--gallery-engine` (defaults to the best non-reference engine), `--gallery-gif` (GIF file name under `docs/assets`, default `real_examples.gif`) and `--gallery-skip` (comma-separated sample idx to leave out, e.g. `12,22,38`). The gallery reads the cached OCR only and never runs an engine. It prints a recommended `PREFERENCE` order for `src/nutrilabel/engines/__init__.py`. The gallery skips engines without real boxes (text-only VLMs).

## Hard-image comparison

Purpose: does a larger detector fix the worst cases? `benchmark/compare_hard.py` takes the documents where a base engine scored lowest and re-runs only those with a candidate engine.

```bash
python -m benchmark.compare_hard --base ultralytics:s --candidate ultralytics:x --n 10
```

The base engine must already have a `predictions.jsonl` from `benchmark.run`. Per-document F1 is computed from that file's stored TP/FP/FN key lists (the definition above, applied to one document); the N lowest are selected, ties by idx, and documents without gold fields are skipped. The candidate runs through the same OCR cache, extractor and scoring as `run.py`, so its OCR is cached under `benchmark/results/ocr/<candidate>/` and reusable. Output: `benchmark/results/compare_<base>_vs_<candidate>.json` (per-document F1, precision, recall and OCR seconds for both engines, plus means) and a Markdown table on stdout. Options: `--n`, `--split`, `--max-side`, `--out`.

The results are a sample of N images chosen as the base engine's worst, so they are not comparable to the full-split numbers (the base engine is biased low on this sample by construction, and picking the worst documents of one engine favours any other engine through regression to the mean: part of the gain of the candidate is selection effect, not detector quality).

Results (test split, the 10 lowest-scoring images of `ultralytics:s` at the time of the recorded run, `benchmark/results/compare_ultralytics-s_vs_ultralytics-x.json`; the "after fix" columns re-score the same 10 images from the cached OCR with the current extractor, no OCR was run again):

| idx | F1 `s` (recorded) | F1 `x` (recorded) | F1 `s` after fix | F1 `x` after fix | OCR s `s` | OCR s `x` |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 0.000 | 0.000 | 1.000 | 1.000 | 107.1 | 65.7 |
| 51 | 0.000 | 0.000 | 1.000 | 1.000 | 127.6 | 112.1 |
| 53 | 0.000 | 0.000 | 1.000 | 1.000 | 68.9 | 55.5 |
| 61 | 0.000 | 0.000 | 0.875 | 0.875 | 1115.9 | 987.4 |
| 173 | 0.000 | 0.111 | 0.000 | 0.111 | 142.8 | 125.2 |
| 184 | 0.000 | 0.125 | 0.000 | 0.125 | 125.1 | 176.0 |
| 120 | 0.057 | 0.057 | 0.057 | 0.057 | 507.6 | 617.6 |
| 124 | 0.105 | 0.333 | 0.235 | 0.500 | 344.5 | 290.2 |
| 21 | 0.118 | 0.286 | 0.118 | 0.267 | 249.7 | 208.2 |
| 99 | 0.125 | 0.125 | 0.125 | 0.125 | 88.4 | 76.2 |
| **mean** | **0.041** | **0.104** | **0.441** | **0.506** | 287.8 | 271.4 |

Reading:

- The larger `x` detector raised the F1 of 4 of the 10 images (idx 173, 184, 124 and 21), left the other 6 unchanged, and lowered none. The mean F1 went from 0.041 to 0.104 in the recorded run; with the current extractor the same 10 images average 0.441 for `s` and 0.506 for `x` (x is still better on the same 4 images and worse on none).
- In the recorded run four images (idx 48, 51, 53 and 61) stayed at 0 with both detectors. For idx 48, 51 and 53 the cached OCR text contained the nutrition values, and the predictions carried the right numbers under the wrong basis (gold per 100 g for idx 48 and 53, per serving for idx 51). This was an extraction problem, not a detector one: idx 48 had a header "Por 100 g (1 Porción)" over a single column, idx 53 a stacked header "Per 100ml" over "Serving*", and idx 51 a line "Serv. Size/Porción/Portion (100g)" whose 100 g was read as a column header. The extractor now handles these cases (see `docs/architecture.md`), and idx 48, 51 and 53 score 1.000 with both detectors. Idx 61 is a very large photo (2236x4160 px, 836 words read) with the table lost among the other text on the pack; the extractor produced only a few low-quality values, until the OCR digit fix stopped reading stray "I" separator tokens as the number 1, after which it scores 0.875 with both detectors. These are readings of the cached OCR and predictions, not a controlled ablation. After the fix the lowest-10 selection of `ultralytics:s` is different (idx 61, 173, 184, 120, 124, 21, 99, 43, 29 and 27); idx 43, 29 and 27 have no `ultralytics:x` OCR cached, so `compare_hard` was not re-run and the recorded JSON is unchanged.
- This is a sample of 10 images chosen as the worst cases of the base engine, so it is not comparable to the full-split F1 (0.770): the base engine is biased low on it by construction, and a mean over 10 images is a noisy estimate. OCR time per image is also noisy here (idx 61 alone took about 1000 s with both detectors); these figures are not a speed comparison of the two sizes.

## Outputs

| File | Written by | Content |
|---|---|---|
| `benchmark/results/summary.json` | `run` | Metrics per engine |
| `benchmark/results/<engine>/predictions.jsonl` | `run` | Per image: gold, prediction, TP/FP/FN keys, OCR seconds, warnings, or the error |
| `benchmark/results/ocr/<engine>/<idx>.json` (`idx` zero-padded to five digits) | `run` | Cached OCR words |
| `benchmark/results/compare_<base>_vs_<candidate>.json` | `compare_hard` | Hard-image comparison of two engines |
| `docs/benchmark_results.md` | `report` | Results table |
| `docs/assets/per_nutrient_f1.png` | `report` | Heatmap of F1 per nutrient and engine |
| `docs/assets/f1_vs_latency.png` | `report` | F1 against median OCR time; drawn only if some engine has a latency |
| `docs/assets/examples/*.jpg`, `docs/assets/real_examples.gif` (or the `--gallery-gif` name) | `report --gallery` | Annotated real examples |

## Current results

Source: `benchmark/results/summary.json`, `test` split. The full table (every engine that has been run, with the latency column) is generated into [benchmark_results.md](benchmark_results.md) by `python -m benchmark.report`, and the per-nutrient chart is `assets/per_nutrient_f1.png`; this page does not repeat the numbers so they cannot drift apart.

Engines without a row there have not been run yet: run `python -m benchmark.run --engines <name>` with the engine installed, then `python -m benchmark.report`. The reference row measures the extractor with the dataset's own OCR tokens (see above), so do not read it as the accuracy of any OCR engine.

`summary.json` records 199 documents for every row (the whole test split).

![F1 per nutrient](assets/per_nutrient_f1.png)

Results are a measurement on a small test split (about 200 images) and carry sampling uncertainty; small differences between engines may not be meaningful.
