from time import perf_counter

import cv2
from config import MODELS, VEHICLES
import easyocr
import torch
from ultralytics import YOLO

from src.ocr import best, recognize


class Detector:
    def __init__(self, weights, device):
        gpu = device == "cuda"
        if gpu and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Select CPU.")
        self.device = device
        self.plates = YOLO(str(weights))
        if len(self.plates.names) != 1:
            raise ValueError("Select a dedicated single-class plate detector.")
        self.vehicles = YOLO(VEHICLES)
        self.reader = easyocr.Reader(["en"], gpu=gpu, model_storage_directory=str(MODELS / "ocr"))

    def boxes(self, model, frame, threshold, classes=None):
        result = model.predict(frame, conf=threshold, device=self.device, classes=classes, verbose=False)[0]
        return [(tuple(map(int, b[:4])), float(b[4]), model.names[int(b[5])])
                for b in result.boxes.data.cpu().tolist()]

    def process(self, frame, detection, ocr, tracker=None):
        start = perf_counter()
        canvas = frame.copy()
        vehicles = self.boxes(self.vehicles, frame, detection, [2, 3, 5, 7])
        plates = self.boxes(self.plates, frame, detection)
        h, w = frame.shape[:2]
        parents = []
        for (x,y,r,b), _, _ in plates:
            cx, cy = (x+r)/2, (y+b)/2
            matches = [( (c-a)*(d-bb), i) for i, ((a,bb,c,d),_,_) in enumerate(vehicles)
                       if a <= cx <= c and bb <= cy <= d]
            parents.append(min(matches)[1] if matches else None)
        boxes = [v[0] for v in vehicles]
        indices = []
        for plate, parent in zip(plates, parents):
            if parent is None:
                parent = len(boxes)
                boxes.append(plate[0])
            indices.append(parent)
        ids = tracker.update(boxes) if tracker else list(range(1,len(boxes)+1))
        for i, ((x,y,r,b), _, kind) in enumerate(vehicles):
            cv2.rectangle(canvas, (x,y), (r,b), (190,110,45), 1)
            cv2.putText(canvas, f"{kind} #{ids[i]}", (x,max(y+16,16)), 0,.5,(225,150,50),1)
        records, crops = [], []
        for ((x,y,r,b), conf, _), parent, idx in zip(plates, parents, indices):
            x,y,r,b = max(0,x),max(0,y),min(w,r),min(h,b)
            crop = frame[y:b,x:r]
            if crop.size == 0:
                continue
            variants = recognize(self.reader, crop)
            reading = best(variants, ocr)
            number = reading.number if reading.confidence >= ocr else ""
            cv2.rectangle(canvas,(x,y),(r,b),(50,210,80),2)
            cv2.putText(canvas, f"{number or 'unread'} {conf:.0%}", (x,max(16,y-4)),0,.55,(50,210,80),2)
            if tracker and not tracker.first_read(ids[idx], number):
                continue
            crops.append(crop.copy())
            records.append(dict(number=number, raw=reading.raw, detection=conf, ocr=reading.confidence,
                                vehicle=vehicles[parent][2] if parent is not None else "unknown",
                                status=reading.status if number else "unreadable", variant=reading.variant,
                                original_text=variants[0].raw, original_confidence=variants[0].confidence,
                                track=ids[idx]))
        elapsed = (perf_counter()-start)*1000
        for row in records:
            row["frame_ms"] = elapsed
        return canvas, records, crops, elapsed

