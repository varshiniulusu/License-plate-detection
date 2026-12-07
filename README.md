# License Plate Detection System

A local Streamlit application for automatic number plate recognition (ANPR). It locates vehicles and plates, shows the original OCR beside the selected reading, and exports annotated clips and detection reports. Storage starts disabled.

## Run on Windows

Install 64-bit Python 3.12 from [Python for Windows](https://www.python.org/downloads/windows/), including the launcher. Open PowerShell in this directory. In VS Code, select the virtual environment's Python interpreter.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

If activation is unavailable, use `.\.venv\Scripts\python -m pip install -r requirements.txt` and `.\.venv\Scripts\python -m streamlit run app.py`. Open the local URL printed by Streamlit. On Linux or macOS use `python3.12 -m venv .venv` and `source .venv/bin/activate`.

The first prediction needs internet access to provision any missing model files. The app loads a checksum-verified, single-class YOLOv8n plate checkpoint, Ultralytics YOLOv8n vehicle weights, and EasyOCR's English models. To fetch just the reference plate weights, run `python models/fetch.py`. To use custom weights, copy a trusted single-class plate checkpoint into `models/` and choose it in the sidebar. Set `ANPR_VEHICLE_MODEL` to a local COCO-compatible checkpoint to override vehicle weights. CPU is the default. For CUDA, install the matching GPU build of PyTorch and torchvision for your driver, verify `torch.cuda.is_available()`, then select CUDA. [Plate model card](https://huggingface.co/Koushim/yolov8-license-plate-detection) · [PyTorch installation selector](https://pytorch.org/get-started/locally/)

## Try the application

- **Image detection** accepts a JPEG, PNG or one of seven synthetic fixtures. Click **Detect plates** to see paired images, crops, timings and OCR variants. The OCR slider controls whether a read is accepted. An unreadable plate remains visible.
- **Video detection** processes each decodable frame of an uploaded MP4, MOV or AVI. Download a silent H.264 MP4 plus a CSV of first accepted reads. Tracks and duplicate suppression last one clip. Short clips work best because Streamlit holds the uploaded and completed media in memory.
- **Live detection** uses the camera on the Streamlit host. Start and stop on the camera page. Leaving the page through the sidebar releases it. The displayed FPS measures inference throughput.
- **Analytics** and **History** read the local SQLite database. Enable storage only for authorized media. The CSV export follows the history filters. Clear history requires explicit confirmation. Use Streamlit's Settings menu for light or dark appearance.

## Prepare an Indian plate dataset

The included training run uses Deepak's **Indian vehicle number plate yolo annotation**. Kaggle metadata lists it as CC0 Public Domain. The archive contains 160 labeled frames from three videos. The importer keeps each clip intact and yields 67 training, 50 validation and 43 test frames. The sample `approach_camera.png` is a PNG conversion of one held-out frame. The seven other sample scenes and the four OCR crops are synthetic. [Kaggle dataset](https://www.kaggle.com/datasets/deepakat002/indian-vehicle-number-plate-yolo-annotation)

```powershell
Invoke-WebRequest 'https://www.kaggle.com/api/v1/datasets/download/deepakat002/indian-vehicle-number-plate-yolo-annotation' -OutFile dataset/raw.zip
python -m training.prepare_kaggle dataset/raw.zip
python models/fetch.py
python -m training.train --weights models/reference.pt --epochs 3 --batch 4 --imgsz 480
python -m training.evaluate outputs/training/plates/weights/best.pt
```

### Alternative dataset for a larger training run

Download the YOLOv8 detection export of **Indian License Plate Number v1** by Mickeys Workspace, published under CC BY 4.0. Retain the export's attribution and license files. Extract under `dataset/raw/`. Select an unaugmented export where available. Review class names, labels and scene coverage before training. [Dataset and attribution](https://universe.roboflow.com/mickeys-workspace/indian-license-plate-number-nzq0t/dataset/1)

The preparation tool expects sibling `images/` and `labels/` folders, optionally nested under existing splits. For every image, provide a same-stem UTF-8 text file with one row per plate in the form `0 x_center y_center width height`. Coordinates are fractions of image width and height. Use an empty file for a confirmed negative. Map plate classes to index zero before import.

Create a CSV with headers `image,group`. Use image paths relative to the export root with forward slashes. Give frames of a clip, repeated vehicles and derived images the same group. Supply every image. Without a manifest the script groups matching Roboflow filename stems and checks byte duplicates, so a manual review for related captures is still needed.

```powershell
python -m training.prepare dataset/raw --groups dataset/groups.csv
python -m training.train --data dataset/prepared/data.yaml --epochs 50 --device cpu
python -m training.evaluate outputs/training/plates/weights/best.pt --split test
Copy-Item outputs/training/plates/weights/best.pt models/best.pt
```

Omit `--groups dataset/groups.csv` for independently captured images. The seeded, group-preserving split targets 70/20/10 by image count. It prints actual counts and writes an absolute dataset path. Choose a new `--out` to prepare another split. Review coverage of motorcycles, buses, trucks, daylight, night, tilt, blur, occlusion and multi-vehicle scenes by split. The source listing does not establish coverage of every condition.

Training uses 640-pixel inputs, transfer learning, brightness and geometry augmentation, validation and checkpoint selection. Choose `--device 0` for the first CUDA GPU. Each run prints its checkpoint path. Training curves, validation plots, confusion matrices and held-out metrics are written under `outputs/`. Reuse the test set only for final scoring. [Ultralytics validation guide](https://docs.ultralytics.com/modes/val/)

## Verify

```powershell
python -m unittest discover -s tests -v
python -m training.evaluate_ocr samples/crops/truth.csv
```

The OCR evaluator takes a CSV with columns `image,number`. Image paths are relative to the CSV. Use manually transcribed, held-out plate crops for a field estimate. The four supplied crops exercise the evaluator with fictional registrations. The report compares original, contrast-enhanced and thresholded reads, plus the selected validated output. It records exact matches, edit-distance character error rate and mean processing time.

[Technical report and architecture](docs/report.md) · [Interview questions and answers](docs/interview.md) · [Training notebook](notebooks/model_training.ipynb) · [Verification record](docs/verification.md)

