"""Normalize the raw RipVIS download into the project layout.

Input  (as downloaded from HF): data/ripvis/<split>/{sampled_images.zip,
yolo_annotations.zip, coco_annotations/}, plus the official eval scripts at
data/ripvis/compute_*.py.

Output layout:
    data/ripvis/<split>/images/            sampled frames (.jpg)
    data/ripvis/train/additional_data/     2466 extra images (CVPRW 2023)
    data/ripvis/<split>/labels/            YOLO polygon labels (.txt)
    data/ripvis/<split>/coco_annotations/  COCO jsons (unchanged)
    scripts/ripvis_eval/                   official metric scripts

Zips and the HF .cache folder are deleted only after their contents are fully
extracted. Safe to re-run (skips existing files, picks up zips that arrived
since the last run).

Usage: python scripts/prepare_ripvis.py
"""

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ripvis"

# inner zip folder -> output folder name ("addittional_data" typo exists upstream)
DIR_MAP = {
    "images": "images",
    "additional_data": "additional_data",
    "addittional_data": "additional_data",
    "labels": "labels",
}


def extract_zip(zip_path: Path, split_dir: Path) -> bool:
    """Extract a RipVIS zip, flattening the wrapper folder. True if complete."""
    if not zip_path.exists():
        print(f"  [skip] {zip_path.name} not present")
        return False

    with zipfile.ZipFile(zip_path) as z:
        entries = [i for i in z.infolist() if not i.is_dir()]
        done = 0
        for info in entries:
            parts = Path(info.filename).parts  # e.g. sampled_images/images/x.jpg
            if len(parts) < 3 or parts[1] not in DIR_MAP:
                print(f"  [warn] unexpected entry, kept as-is: {info.filename}")
                target = split_dir / Path(*parts[1:])
            else:
                target = split_dir / DIR_MAP[parts[1]] / Path(*parts[2:])
            if target.exists() and target.stat().st_size == info.file_size:
                done += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            done += 1
    print(f"  [ok] {zip_path.name}: {done}/{len(entries)} files -> {split_dir}")
    if done == len(entries):
        zip_path.unlink()
        return True
    return False


def main() -> None:
    for split in ("train", "val"):
        print(f"== {split} ==")
        split_dir = DATA / split
        extract_zip(split_dir / "sampled_images.zip", split_dir)
        extract_zip(split_dir / "yolo_annotations.zip", split_dir)

    eval_dir = ROOT / "scripts" / "ripvis_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for script in DATA.glob("compute_*.py"):
        shutil.move(str(script), eval_dir / script.name)
        print(f"[ok] moved {script.name} -> scripts/ripvis_eval/")

    cache = DATA / ".cache"
    if cache.exists() and not list(DATA.glob("*/sampled_images.zip")):
        shutil.rmtree(cache)
        print("[ok] removed HF .cache")


if __name__ == "__main__":
    main()
