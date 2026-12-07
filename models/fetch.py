import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

URL = "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt"
SHA = "2d95861825bb4184404344c9cf809f40fd31dba785fe54e8ba5b9a3583789822"


def fetch():
    dest = Path(__file__).with_name("reference.pt")
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == SHA:
        return dest
    with urlopen(URL, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Checkpoint checksum differs from the published reference.")
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(dest)
    return dest


if __name__ == "__main__":
    print(fetch())

