import argparse
import json
from pathlib import Path
from config import ROOT
from ultralytics import YOLO

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("--data",default="dataset/prepared/data.yaml")
    p.add_argument("--device",default="cpu")
    p.add_argument("--split",choices=["val","test"],default="test")
    args = p.parse_args()
    metrics = YOLO(args.weights).val(data=str(Path(args.data).resolve()),split=args.split,device=args.device,
            plots=True,workers=0,project=str(ROOT/"outputs/evaluation"),name=args.split)
    prec, recall = float(metrics.box.mp),float(metrics.box.mr)
    report = dict(precision=prec,recall=recall,f1=2*prec*recall/max(prec+recall,1e-12),
                  map50=float(metrics.box.map50),map50_95=float(metrics.box.map),ms_per_image=metrics.speed)
    print(json.dumps(report,indent=2))
    (Path(metrics.save_dir)/"metrics.json").write_text(json.dumps(report,indent=2))

