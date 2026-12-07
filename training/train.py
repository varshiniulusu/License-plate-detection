import argparse
from pathlib import Path
from config import ROOT
from ultralytics import YOLO

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",default="dataset/prepared/data.yaml")
    p.add_argument("--weights",default="yolov8n.pt")
    p.add_argument("--device",default="cpu")
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--batch",type=int,default=8)
    args = p.parse_args()
    model = YOLO(args.weights)
    model.train(data=str(Path(args.data).resolve()),device=args.device,epochs=args.epochs,
                batch=args.batch,imgsz=args.imgsz,seed=42,workers=0,plots=True,
                degrees=6.,perspective=.0002,fliplr=0.,hsv_v=.4,
                project=str(ROOT/"outputs/training"),name="plates")
    print("Best validation checkpoint:",model.trainer.best)

