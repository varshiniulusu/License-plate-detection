# Verification record

## Detector experiment

A three-epoch CPU run fine-tuned the reference YOLOv8n plate detector at 480 pixels with batch size four. The 160 source images came from three videos. Each video stayed entirely within one partition, producing 67 training, 50 validation and 43 test frames. Only one camera sequence contributes to the test result. The reference checkpoint's pretraining data lineage was not independently audited.

| Held-out metric | Result |
| --- | ---: |
| Frames / labeled plates | 43 / 68 |
| Precision | 0.4794 |
| Recall | 0.3824 |
| F1 | 0.4254 |
| mAP at IoU 0.50 | 0.3138 |
| mAP averaged over IoU 0.50–0.95 | 0.1096 |
| Detector inference per image | 19.75 ms |

The validation-selected checkpoint is available locally at `models/best.pt`. Choose **best.pt** in the dashboard to use it. **Reference YOLOv8n** selects the original downloaded checkpoint. Low recall indicates that the custom detector missed many plates at the reported operating point. The short training run and limited footage support a reproducible demonstration. They do not establish performance across sites.

[Evaluation JSON](../outputs/evaluation/test/metrics.json) · [Test confusion matrix](../outputs/evaluation/test/confusion_matrix.png) · [Training curves](../outputs/training/plates/results.png)

## OCR experiment

EasyOCR processed four synthetic crops with ten ground-truth characters each. Original and processed rows measure cleaned OCR before positional correction. The final row includes selection and positional correction. Mean time for three OCR passes was 4.33 seconds per crop on the CPU during concurrent testing.

| Crop or selection | Exact matches | CER | Character accuracy |
| --- | ---: | ---: | ---: |
| Original | 2/4 | 10% | 90% |
| Enhanced | 2/4 | 10% | 90% |
| Adaptive threshold | 1/4 | 12.5% | 87.5% |
| Selected and validated | 3/4 | 2.5% | 97.5% |

Each exact-match result changes by 25 percentage points with one different reading. A population-level recognition estimate requires more independent, manually transcribed real scenes.

## Application verification

- Nine automated tests passed under Python 3.12.16 on Windows CPU. Coverage includes common and unfamiliar formats, confidence gating, preprocessing, invalid image/video input, group splitting, duplicate suppression, SQLite operations and simulated webcam start/stop.
- Streamlit AppTest opened all six views. A separate integration run detected the clear sample, saved the result in a temporary database, loaded analytics and history, and deleted the record through the dashboard.
- The reference detector and actual EasyOCR models read `AP39AB1234` end to end on the clear synthetic scene. They found two plate regions in the two-vehicle fixture and zero in the blank fixture. At detector/OCR thresholds of 0.25/0.45, the real traffic sample yielded zero plate boxes and the tilted one-plate fixture yielded two. Accepted reads on degraded images were not all independently scored.
- A four-frame translated synthetic clip produced a decodable four-frame H.264 MP4 with one accepted registration event. Run `python -m tests.smoke_media` to repeat the media checks.
- Dependency verification with `python -m pip check` passed. Physical webcam capture, GPU execution, long clips and real-time speed on deployment hardware remain unverified.

