import argparse
import csv
import json
import re
from pathlib import Path
from time import perf_counter

import cv2
import easyocr
from config import MODELS
from src.ocr import best, recognize


def distance(a,b):
    row = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt = [i]
        for j,y in enumerate(b,1):
            nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row = nxt
    return row[-1]


def evaluate(manifest,device):
    reader = easyocr.Reader(["en"],gpu=device=="cuda",model_storage_directory=str(MODELS/"ocr"))
    totals = {}
    n = chars = elapsed = 0
    with manifest.open(newline="",encoding="utf-8-sig") as f:
        for sample in csv.DictReader(f):
            expected = sample["number"].strip().upper()
            if not expected or not expected.isalnum():
                raise ValueError("Expected a ground-truth alphanumeric registration.")
            image = cv2.imread(str(manifest.parent/sample["image"]))
            if image is None:
                raise ValueError(f"Unreadable crop: {sample['image']}")
            start = perf_counter()
            variants = recognize(reader,image)
            elapsed += perf_counter()-start
            n += 1
            chars += len(expected)
            readings = {v.variant:re.sub("[^A-Z0-9]","",v.raw.upper()) for v in variants}
            readings["selected_validated"] = best(variants).number
            for name,number in readings.items():
                errors, exact = totals.get(name,(0,0))
                totals[name] = errors+distance(expected,number), exact+(number==expected)
    if not n:
        raise ValueError("Manifest contains no crops.")
    return dict(crops=n,mean_ms=1000*elapsed/n,variants={k:dict(cer=e/chars,
                character_accuracy=max(0,1-e/chars),exact_accuracy=m/n) for k,(e,m) in totals.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args = p.parse_args()
    print(json.dumps(evaluate(args.manifest,args.device),indent=2))

