"""
Run YOLO instance segmentation on the RipVIS val split and save predictions
in COCO-result format (list of annotation dicts) for use with the official
RipVIS eval scripts.

Output JSON schema per annotation:
    image_id    : int   — matched from val.json via filename
    category_id : 1     — rip_currents
    segmentation: RLE   — pycocotools RLE dict {size, counts}
    bbox        : [x,y,w,h]
    area        : float
    score       : float — model confidence
    id          : int   — sequential (required by gt_coco.loadRes)

Usage:
    python -m src.evaluation.predict \\
        --weights experiments/<date>_<model>/weights/best.pt \\
        --output  experiments/<date>_<model>/predictions_val.json

Run from project root  ripcurr/
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as maskUtils
from ultralytics import YOLO

PROJECT_ROOT    = Path(__file__).resolve().parents[2]
VAL_IMAGES_DIR  = PROJECT_ROOT / "data" / "ripvis" / "val" / "images"
VAL_GT_JSON     = PROJECT_ROOT / "data" / "ripvis" / "val" / "coco_annotations" / "val.json"
CONF_THRESHOLD  = 0.25   # fixed across all models — must match paper


def _build_name_to_id(gt_path: Path) -> dict[str, int]:
    with open(gt_path) as f:
        gt = json.load(f)
    mapping = {}
    for img in gt["images"]:
        # val.json stores bare filenames (e.g. 'RipVIS-026_00001.jpg')
        mapping[img["file_name"]] = img["id"]
        mapping[Path(img["file_name"]).name] = img["id"]
    return mapping


def predict_val(weights: str, output: str, conf: float = CONF_THRESHOLD) -> None:
    name_to_id = _build_name_to_id(VAL_GT_JSON)

    image_paths = sorted(
        list(VAL_IMAGES_DIR.glob("*.jpg")) + list(VAL_IMAGES_DIR.glob("*.png"))
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {VAL_IMAGES_DIR}")

    model = YOLO(weights)

    annotations: list[dict] = []
    ann_id = 1
    skipped = 0

    for img_path in image_paths:
        image_id = name_to_id.get(img_path.name)
        if image_id is None:
            skipped += 1
            continue

        results = model.predict(str(img_path), conf=conf, verbose=False)[0]

        if results.masks is None:
            continue

        orig_h, orig_w = results.orig_shape

        for i, mask_tensor in enumerate(results.masks.data):
            score = float(results.boxes.conf[i])

            # Convert mask tensor → uint8 numpy at original image resolution
            mask_np = mask_tensor.cpu().numpy().astype(np.uint8)
            if mask_np.shape != (orig_h, orig_w):
                mask_np = cv2.resize(
                    mask_np, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                )

            # Encode as RLE (pycocotools expects Fortran-order array)
            rle = maskUtils.encode(np.asfortranarray(mask_np))
            rle["counts"] = rle["counts"].decode("utf-8")

            area = float(maskUtils.area(rle))
            bbox = [float(v) for v in maskUtils.toBbox(rle)]  # [x, y, w, h]

            annotations.append(
                {
                    "id":           ann_id,
                    "image_id":     image_id,
                    "category_id":  1,
                    "segmentation": rle,
                    "bbox":         bbox,
                    "area":         area,
                    "score":        score,
                    "iscrowd":      0,
                }
            )
            ann_id += 1

    if skipped:
        print(f"[warn] {skipped} images had no matching image_id in val.json")

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(annotations, f)

    print(
        f"Saved {len(annotations)} predictions from {len(image_paths) - skipped} images"
        f" (conf >= {conf}) → {output_path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict RipVIS val → COCO JSON")
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--output",  required=True, help="Output predictions_val.json")
    parser.add_argument("--conf",    type=float, default=CONF_THRESHOLD)
    args = parser.parse_args()

    predict_val(args.weights, args.output, args.conf)
