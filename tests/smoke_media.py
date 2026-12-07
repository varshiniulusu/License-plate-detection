"""Run real CPU inference and video encoding on the bundled fixtures."""
from pathlib import Path
import json
import tempfile
import cv2
import numpy as np
from models.fetch import fetch
from src.detector import Detector
from src.media import process_video


def run():
    detector = Detector(fetch(),"cpu")
    images = {}
    for image in sorted(Path("samples").glob("*.png")):
        frame = cv2.imread(str(image))
        _,rows,_,ms = detector.process(frame,.25,.45)
        images[image.stem] = dict(plates=len(rows),accepted=sum(bool(r["number"]) for r in rows),
                                      vehicle_types=[r["vehicle"] for r in rows],ms=round(ms))
        if image.stem=="clear":
            assert any(r["number"]=="AP39AB1234" for r in rows)
        if image.stem=="no_plate":
            assert not rows
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/"motion.avi"
        frame = cv2.imread("samples/clear.png")
        h,w = frame.shape[:2]
        writer = cv2.VideoWriter(str(src),cv2.VideoWriter_fourcc(*"MJPG"),5,(w,h))
        for dx in (0,5,10,15):
            writer.write(cv2.warpAffine(frame,np.float32([[1,0,dx],[0,1,0]]),(w,h)))
        writer.release()
        mp4, rows = process_video(src.read_bytes(),".avi",detector,.25,.45,lambda n,total: None)
        out = Path(tmp)/"output.mp4"
        out.write_bytes(mp4)
        cap = cv2.VideoCapture(str(out))
        frames = 0
        while cap.read()[0]:
            frames += 1
        cap.release()
        assert frames==4 and [r["number"] for r in rows]==["AP39AB1234"]
    print(json.dumps(dict(images=images,video_frames=frames,video_reads=len(rows)),indent=2))


if __name__=="__main__":
    run()

