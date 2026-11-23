# Benchmark results

| Engine | F1 | Precision | Recall | Perfect labels | OCR value recall | OCR s/img (median) |
|---|---:|---:|---:|---:|---:|---:|
| Google Cloud Vision (reference*) | **0.848** | 0.901 | 0.800 | 43.7% | 98.0% | - |
| Ultralytics OCR (YOLO26-s text detector + PP-OCRv6 recognizer), `ultralytics:s` | **0.753** | 0.786 | 0.723 | 21.6% | 95.8% | 119.008 |
| RapidOCR (ONNX) | **0.738** | 0.866 | 0.643 | 18.6% | 88.3% | 5.661 |
| docTR | **0.713** | 0.824 | 0.628 | 19.1% | 80.6% | 4.068 |
| EasyOCR | **0.547** | 0.682 | 0.457 | 6.0% | 52.3% | 8.644 |

*199 images, `test` split. \*The reference row uses the dataset's own Google Cloud Vision tokens, so it measures the extractor with near-perfect OCR.*
