# Automatic number plate recognition

## Abstract and problem statement

A parking operator reviewing a clip needs both the vehicle context and a legible registration. Small text, reflections, motion and two-line layouts complicate transcription. This project combines independent vehicle and plate localization with crop-level text recognition and presents enough intermediate evidence to review each read.

## Background and objectives

Manual entry requires an operator for every arrival. Classical pipelines often use edges, character segmentation and fixed templates, which can be sensitive to viewpoint and font. The proposed system learns the plate region, then applies a reusable OCR model. Its objectives are multi-plate localization, legible annotation, repeat suppression in a stream and reproducible evaluation.

## Literature survey

The original YOLO paper formulated detection as a single network prediction over an image. The Indian Licence Plate Dataset in the Wild study describes variation in Indian fonts and plate layouts and evaluates a two-stage localization and recognition approach. These motivate testing localization and transcription independently. [Redmon et al.](https://arxiv.org/abs/1506.02640) · [Indian Licence Plate Dataset in the Wild](https://arxiv.org/abs/2111.06054)

## Architecture and data flow

```mermaid
flowchart LR
    I[Image, video or webcam] --> F[OpenCV BGR frame]
    F --> V[Vehicle YOLO]
    F --> P[Plate YOLO]
    V --> A[Associate by containment]
    P --> A
    A --> T[Session tracks]
    A --> C[Plate crop]
    C --> O[Original and enhanced OCR]
    O --> R[Validate registration]
    R --> D[Dashboard and annotated output]
    T --> D
    D -->|Opt in| S[(SQLite)]
```

## UML sequence

```mermaid
sequenceDiagram
    actor Operator
    Operator->>Dashboard: Select source and thresholds
    Dashboard->>Detector: Process frame
    Detector->>Tracker: Match vehicle or orphan plate boxes
    Detector->>OCR: Read plate crop variants
    OCR->>Validator: Normalize recognized text
    Validator-->>OCR: Registration and format status
    OCR-->>Detector: Best text, source and confidence
    Detector-->>Dashboard: Annotations, crops and records
    opt Operator enables storage
        Dashboard->>SQLite: Insert records in transaction
    end
```

## Methodology and implementation

Both detectors run on the full frame so a missed vehicle can still yield a plate. The smallest vehicle containing the plate center supplies its type. Greedy intersection-over-union matching associates adjacent boxes into session-local tracks. The first accepted registration is reported per track and per number within each clip. Fast motion, overlapping vehicles or an incorrect early read can merge or fragment identities.

The OCR stage resizes a crop, finds candidate quadrilateral boundaries, warps suitable contours and applies contrast-limited adaptive histogram equalization, denoising, sharpening and thresholding. It reads the original and two processed views. It groups words by row, averages confidence weighted by text length and prefers an eligible format match, then higher confidence. The rules constrain ambiguous letters and digits by their position. An unfamiliar format remains visible with its original OCR and review status. OCR confidence is a model score and can be high on a wrong read.

The dashboard runs locally with Python 3.12, PyTorch, Ultralytics, OpenCV, EasyOCR and Streamlit. A CPU supports all paths, a CUDA-capable GPU can shorten inference and training, and a host webcam enables live input. SQLite stores one timestamp with timezone, raw and normalized text, model scores, source, vehicle type and frame time. Database operations use transactions. Images and clips are processed in memory or temporary files. The history view assumes a trusted local operator.

## Testing, results and discussion

See the verification record for executed checks. Detector evaluation matches annotated boxes using IoU, reports precision, recall, F1 and mAP across IoU thresholds, and saves plots. OCR evaluation aligns predicted and reference strings using insertion, deletion and substitution costs. Exact plate accuracy requires every character to match. A detector miss prevents an end-to-end read, so crop-only scores should be reported separately from whole-image results.

## Applications, limitations and future scope

Authorized operators can use the preview and history to assist smart parking, toll review, campus entry, residential parking, commercial access and traffic-flow studies. A human review step is appropriate before charging or granting access. Raw OCR and crops make disagreements inspectable. Tiny characters, glare, partial plates, atypical layouts and unfamiliar camera angles can cause errors. CPU inference speed depends heavily on the number of crops per frame.

Future work could compare temporal voting with the current first-read strategy, evaluate two-line ordering, stratify results by scene condition and calibrate confidence on held-out footage. Access-controlled deployments would need authentication and a retention policy appropriate to the operator. The local prototype links detections to image evidence and provides separate evaluation paths for each recognition stage.

## References

[YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8/) · [EasyOCR](https://github.com/JaidedAI/EasyOCR) · [OpenCV image processing](https://docs.opencv.org/4.x/d7/dbd/group__imgproc.html) · [Dataset and model sources](../README.md)

