"""
Training wrapper for fair-comparison YOLO segmentation experiments.

Merges _base_fair.yaml + model-specific config (+ optional extra override),
then calls YOLO.train().  Saves a full merged-config snapshot into the
Ultralytics experiment directory.

Usage — Phase A (baseline):
    python -m src.training.train --config configs/train/yolov8n_seg_baseline.yaml
    python -m src.training.train --config configs/train/yolo11n_seg_baseline.yaml
    python -m src.training.train --config configs/train/yolo26n_seg_baseline.yaml

Usage — Phase B (fine-tune):
    python -m src.training.train \\
        --config configs/train/yolo26n_seg_finetune.yaml \\
        --model  experiments/20260614_yolo26n_seg_baseline/weights/best.pt

Usage — Smoke test (~3 epochs, 5 % data):
    python -m src.training.train \\
        --config       configs/train/yolov8n_seg_baseline.yaml \\
        --extra-config configs/train/_smoke_test.yaml

Usage — Resume interrupted run (auto-detects latest experiment):
    python -m src.training.train --config configs/train/yolov8n_seg_baseline.yaml --resume

    Or point to a specific experiment directory:
    python -m src.training.train \\
        --config configs/train/yolov8n_seg_baseline.yaml \\
        --resume experiments/20260614_yolov8n_seg_baseline

All commands must be run from the project root  ripcurr/
"""

import argparse
import yaml
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG  = PROJECT_ROOT / "configs" / "train" / "_base_fair.yaml"
DATA_CONFIG  = PROJECT_ROOT / "configs" / "data"  / "ripvis.yaml"
EXPERIMENTS  = PROJECT_ROOT / "experiments"


def _load_merged(*yamls: Path) -> dict:
    """Load and merge YAML files left-to-right (later files override earlier)."""
    cfg: dict = {}
    for path in yamls:
        with open(path) as f:
            cfg.update(yaml.safe_load(f) or {})
    return cfg


def _find_latest_experiment(cfg_name: str) -> Path | None:
    """Return the most recently modified experiments/*_<cfg_name> directory."""
    if not EXPERIMENTS.exists():
        return None
    matches = sorted(
        EXPERIMENTS.glob(f"*_{cfg_name}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return matches[0] if matches else None


def run(
    config_path: str,
    model_override: str | None = None,
    extra_config: str | None = None,
    device_override: str | None = None,
    resume: str | bool = False,
) -> Path:
    # ── Merge configs ────────────────────────────────────────────────────────
    yamls: list[Path] = [BASE_CONFIG, Path(config_path)]
    if extra_config:
        yamls.append(Path(extra_config))
    cfg = _load_merged(*yamls)

    # ── Resolve model weight ─────────────────────────────────────────────────
    model_weight = model_override or cfg.pop("model", None)
    if model_weight is None:
        raise ValueError(
            "No model weight provided. Set 'model:' in config or pass --model flag.\n"
            "Fine-tune example:\n"
            "  python -m src.training.train "
            "--config configs/train/yolo26n_seg_finetune.yaml "
            "--model experiments/<date>_yolo26n_seg_baseline/weights/best.pt"
        )

    weight_path = Path(model_weight)
    # Skip the exists-check for hub aliases like 'yolov8n-seg.pt'
    if "/" in model_weight or "\\" in model_weight:
        if not weight_path.exists():
            raise FileNotFoundError(
                f"Model weight not found: {weight_path.resolve()}\n"
                "Verify the path and re-run."
            )

    # ── Build experiment name (date-prefixed) ─────────────────────────────────
    cfg_name = cfg.pop("name")
    run_name = f"{datetime.now().strftime('%Y%m%d')}_{cfg_name}"

    # ── Apply overrides ───────────────────────────────────────────────────────
    if device_override is not None:
        cfg["device"] = device_override

    cfg["data"]    = str(DATA_CONFIG)
    cfg["project"] = str(EXPERIMENTS)
    cfg["name"]    = run_name

    # ── Handle resume ─────────────────────────────────────────────────────────
    actual_weight = str(weight_path)

    if resume:
        if isinstance(resume, bool):
            # --resume flag with no value → auto-detect latest experiment
            exp_dir = _find_latest_experiment(cfg_name)
            if exp_dir is None:
                raise FileNotFoundError(
                    f"Cannot resume — no experiment directory found matching "
                    f"*_{cfg_name} under {EXPERIMENTS}\n"
                    "Specify the dir explicitly: --resume experiments/<date>_<name>"
                )
            print(f"[resume] Auto-detected: {exp_dir.name}")
        else:
            # --resume <path> → use the specified directory
            exp_dir = Path(resume)
            if not exp_dir.exists():
                raise FileNotFoundError(f"Resume directory not found: {exp_dir}")

        last_pt = exp_dir / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"Cannot resume — last.pt not found: {last_pt}")

        actual_weight = str(last_pt)
        cfg["resume"] = True
        model = YOLO(actual_weight)
    else:
        model = YOLO(actual_weight)

    # ── Config snapshot (everything that goes into .train()) ──────────────────
    snapshot = {
        "_source_config": config_path,
        "_base_config":   str(BASE_CONFIG),
        "_model":         actual_weight,
        **cfg,
    }

    # ── Train ─────────────────────────────────────────────────────────────────
    model.train(**cfg)

    save_dir = Path(model.trainer.save_dir)
    with open(save_dir / "config_snapshot.yaml", "w") as f:
        yaml.dump(snapshot, f, default_flow_style=False, sort_keys=False)

    print(f"\nExperiment saved → {save_dir}")
    return save_dir


if __name__ == "__main__":
    import torch.multiprocessing
    torch.multiprocessing.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="Train YOLO-seg on RipVIS")
    parser.add_argument(
        "--config", required=True,
        help="Path to model config YAML (merged on top of _base_fair.yaml)",
    )
    parser.add_argument(
        "--model", default=None,
        help="Override model weight path (required for fine-tune phase B)",
    )
    parser.add_argument(
        "--extra-config", default=None,
        help="Third YAML merged last, e.g. configs/train/_smoke_test.yaml",
    )
    parser.add_argument(
        "--device", default=None,
        help="Override device: '0', 'cpu', '0,1', etc.",
    )
    parser.add_argument(
        "--resume", nargs="?", const=True, default=False,
        help=(
            "Resume interrupted run.  No value = auto-detect latest experiment.  "
            "Pass a directory path to resume from a specific run."
        ),
    )
    args = parser.parse_args()

    run(
        config_path     = args.config,
        model_override  = args.model,
        extra_config    = args.extra_config,
        device_override = args.device,
        resume          = args.resume,
    )
