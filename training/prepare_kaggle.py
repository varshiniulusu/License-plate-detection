"""Import Deepak's Indian vehicle number plate YOLO annotation ZIP."""
import argparse
import csv
import tempfile
from pathlib import Path
from zipfile import ZipFile
from training.prepare import prepare


def convert(archive, out):
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, ZipFile(archive) as z:
        base = Path(tmp)
        (base/"images").mkdir()
        (base/"labels").mkdir()
        if z.read("classes.txt").decode().strip() != "number_plate":
            raise ValueError("Unexpected class mapping")
        rows = []
        for member in sorted(z.namelist()):
            p = Path(member)
            if p.suffix.lower() != ".jpg":
                continue
            group = p.parent.name
            name = group + "_" + p.stem
            image = base/"images"/(name+".jpg")
            image.write_bytes(z.read(member))
            (base/"labels"/(name+".txt")).write_bytes(z.read(member[:-4]+".txt"))
            rows.append((image.relative_to(base).as_posix(),group))
        manifest = base/"groups.csv"
        with manifest.open("w",newline="") as f:
            w = csv.writer(f)
            w.writerow(["image","group"])
            w.writerows(rows)
        return prepare(base,out,manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--out",type=Path,default=Path("dataset/prepared"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    print(convert(args.archive,args.out))

