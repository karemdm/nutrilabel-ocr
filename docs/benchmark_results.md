# Benchmark results

| Engine | F1 | Precision | Recall | Perfect labels | OCR value recall | OCR value recall (strict) | OCR s/img (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Google Cloud Vision (reference*) | **0.848** | 0.901 | 0.801 | 43.7% | 98.0% | 95.0% | - |
| Ultralytics OCR (YOLO26-s text detector + PP-OCRv6 recognizer), `ultralytics:s` | **0.770** | 0.806 | 0.738 | 22.1% | 95.8% | 93.8% | 119.008 |
| RapidOCR (ONNX) | **0.742** | 0.869 | 0.646 | 19.1% | 88.3% | 83.8% | 5.661 |
| docTR | **0.730** | 0.847 | 0.642 | 20.1% | 80.6% | 75.9% | 4.068 |
| EasyOCR | **0.549** | 0.684 | 0.459 | 6.0% | 52.5% | 45.4% | 8.644 |

*199 images, `test` split. \*The reference row uses the dataset's own Google Cloud Vision tokens, so it measures the extractor with near-perfect OCR.*
