import math
from pathlib import Path
import subprocess
import tempfile
import cv2
import imageio_ffmpeg

from src.tracker import Tracker


def preview_frame(data, suffix):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("preview" + suffix)
        path.write_bytes(data)
        capture = cv2.VideoCapture(str(path))
        try:
            ok, frame = capture.read()
            if not ok:
                raise ValueError("The video contains no readable frames.")
            return frame
        finally:
            capture.release()


def process_video(data, suffix, engine, det, ocr, update):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        source, dest = root / ("input" + suffix), root / "output.mp4"
        source.write_bytes(data)
        cap = cv2.VideoCapture(str(source))
        encoder = None
        rows, tracks = [], Tracker()
        try:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("The video contains no readable frames.")
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if math.isfinite(fps) and fps > 0 else 25
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            height, width = frame.shape[:2]
            encoder = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
                "-i", "-", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)], stdin=subprocess.PIPE)
            count = 0
            while ok:
                annotated, new, _, _ = engine.process(frame, det, ocr, tracks)
                rows.extend(dict(row, frame=count, seconds=round(count / fps, 3)) for row in new)
                encoder.stdin.write(annotated.tobytes())
                count += 1
                update(count, total)
                ok, frame = cap.read()
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise ValueError("MP4 encoding failed.")
            return dest.read_bytes(), rows
        finally:
            cap.release()
            if encoder is not None and encoder.poll() is None:
                encoder.kill()
                encoder.wait()

