"""Prepare a one-class YOLO export, preserving capture or vehicle groups."""
import argparse
import csv
import hashlib
import random
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml


def prepare(source, dest, group_file=None, seed=42):
    if dest.exists():
        raise ValueError(f"Choose a new output directory: {dest}")
    groups = {}
    if group_file:
        with open(group_file, newline="", encoding="utf-8-sig") as f:
            groups = {row["image"]:row["group"] for row in csv.DictReader(f)}
    grouped = defaultdict(list)
    seen = {}
    for image in sorted(source.rglob("*")):
        if image.parent.name != "images" or image.suffix.lower() not in {".jpg",".jpeg",".png"}:
            continue
        label = image.parent.parent / "labels" / (image.stem + ".txt")
        if not label.exists():
            raise ValueError(f"Missing label for {image}. Use an empty label for a negative example.")
        for line in label.read_text().splitlines():
            cls, x,y,w,h = line.split()
            if cls != "0" or not all(0 <= float(v) <= 1 for v in (x,y,w,h)) or min(float(w),float(h)) <= 0:
                raise ValueError(f"Invalid single-class YOLO box in {label}")
        rel = image.relative_to(source).as_posix()
        group = groups[rel] if group_file else image.stem.split(".rf.")[0]
        if not group:
            raise ValueError(f"Missing group for {rel}")
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in seen:
            if seen[digest] != group:
                raise ValueError(f"Duplicate image in different groups: {rel}. Assign the same group.")
            continue
        seen[digest] = group
        grouped[group].append((image, label, digest))
    if len(grouped) < 3:
        raise ValueError("Provide at least three independent groups.")
    keys = list(grouped)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda k: -len(grouped[k]))
    splits = ["train","val","test"]
    targets = dict(zip(splits,[len(seen)*r for r in (.7,.2,.1)]))
    counts = dict.fromkeys(splits,0)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"prepared"
        for idx,key in enumerate(keys):
            empty = [s for s in splits if counts[s]==0]
            choices = empty if len(keys)-idx == len(empty) else splits
            split = max(choices,key=lambda s:targets[s]-counts[s])
            for image,label,digest in grouped[key]:
                for file,kind in [(image,"images"),(label,"labels")]:
                    folder = stage/kind/split
                    folder.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(file,folder/(digest+file.suffix.lower()))
                counts[split]+=1
        template = Path(__file__).resolve().parents[1]/"dataset"/"data.yaml"
        config = yaml.safe_load(template.read_text())
        config["path"] = dest.resolve().as_posix()
        (stage/"data.yaml").write_text(yaml.safe_dump(config),encoding="utf-8")
        stage.rename(dest)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--out",type=Path,default=Path("dataset/prepared"))
    p.add_argument("--groups",type=Path)
    args = p.parse_args()
    print(prepare(args.source,args.out,args.groups))

