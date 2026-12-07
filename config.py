import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
CACHE.mkdir(exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
MODELS = ROOT / "models"
DB = ROOT / "database" / "detections.db"
VEHICLES = os.getenv("ANPR_VEHICLE_MODEL", str(MODELS / "yolov8n.pt"))

