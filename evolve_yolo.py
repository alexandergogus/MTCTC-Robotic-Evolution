from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def load_candidate(path):
    spec = importlib.util.spec_from_file_location(
        "yolo_evolution_candidate", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not callable(getattr(module, "get_config", None)):
        raise ValueError("Candidate must define get_config()")

    return module


def clamp_config(raw):
    """Keep generated training configurations inside safe ranges."""

    cfg = dict(raw)

    cfg["imgsz"] = int(max(320, min(1024, cfg.get("imgsz", 640))))
    cfg["batch"] = int(max(2, min(32, cfg.get("batch", 8))))

    if cfg.get("optimizer") not in ("AdamW", "SGD"):
        cfg["optimizer"] = "AdamW"

    cfg["lr0"] = float(max(0.00001, min(0.02, cfg.get("lr0", 0.001))))
    cfg["lrf"] = float(max(0.001, min(0.2, cfg.get("lrf", 0.01))))

    for key, low, high, default in [
        ("hsv_h", 0.0, 0.1, 0.015),
        ("hsv_s", 0.0, 1.0, 0.7),
        ("hsv_v", 0.0, 1.0, 0.4),
        ("degrees", 0.0, 45.0, 10.0),
        ("translate", 0.0, 0.3, 0.1),
        ("scale", 0.0, 0.9, 0.5),
        ("fliplr", 0.0, 1.0, 0.5),
        ("mosaic", 0.0, 1.0, 1.0),
    ]:
        cfg[key] = float(max(low, min(high, cfg.get(key, default))))

    cfg["close_mosaic"] = int(max(0, min(20, cfg.get("close_mosaic", 5))))
    cfg["patience"] = int(max(3, min(20, cfg.get("patience", 8))))

    return cfg


def read_segmentation_metrics(result):
    seg = getattr(result, "seg", None)

    if seg is not None:
        return {
            "precision": float(seg.mp),
            "recall": float(seg.mr),
            "map50": float(seg.map50),
            "map50_95": float(seg.map),
        }

    # Fallback for different Ultralytics versions.
    values = getattr(result, "results_dict", {})

    def find_metric(terms):
        for key, value in values.items():
            name = str(key).lower()
            if all(term in name for term in terms):
                return float(value)
        return 0.0

    return {
        "precision": find_metric(["precision", "(m)"]),
        "recall": find_metric(["recall", "(m)"]),
        "map50": find_metric(["map50", "(m)"]),
        "map50_95": find_metric(["map50-95", "(m)"]),
    }


def evaluate(program_path):
    started = time.perf_counter()

    try:
        import torch
        from ultralytics import YOLO

        candidate = load_candidate(program_path)
        cfg = clamp_config(candidate.get_config())

        data_yaml = Path(os.environ["MTCTC_YOLO_DATA"]).resolve()
        base_model = Path(os.environ["MTCTC_YOLO_BASE"]).resolve()

        if not data_yaml.is_file():
            raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

        if not base_model.is_file():
            raise FileNotFoundError(f"Base model not found: {base_model}")

        epochs = int(os.getenv("MTCTC_YOLO_EPOCHS", "15"))
        device = os.getenv("MTCTC_YOLO_DEVICE", "0")

        code_hash = hashlib.sha256(
            Path(program_path).read_bytes()
        ).hexdigest()[:16]

        output_root = ROOT / "openevolve_yolo_output"
        cache_dir = output_root / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        cache_file = cache_dir / f"{code_hash}.json"

        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        run_dir = output_root / "training_runs" / code_hash
        run_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 65)
        print(f"YOLO CANDIDATE: {code_hash}")
        print(json.dumps(cfg, indent=2))
        print("=" * 65)

        model = YOLO(str(base_model))

        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=cfg["imgsz"],
            batch=cfg["batch"],
            optimizer=cfg["optimizer"],
            lr0=cfg["lr0"],
            lrf=cfg["lrf"],
            hsv_h=cfg["hsv_h"],
            hsv_s=cfg["hsv_s"],
            hsv_v=cfg["hsv_v"],
            degrees=cfg["degrees"],
            translate=cfg["translate"],
            scale=cfg["scale"],
            fliplr=cfg["fliplr"],
            mosaic=cfg["mosaic"],
            close_mosaic=cfg["close_mosaic"],
            patience=cfg["patience"],
            device=device,
            workers=0,
            project=str(run_dir),
            name="train",
            exist_ok=True,
            plots=False,
            verbose=False,
            seed=42,
        )

        best_weights = run_dir / "train" / "weights" / "best.pt"

        if not best_weights.is_file():
            raise FileNotFoundError(
                f"Training did not produce best.pt: {best_weights}"
            )

        validation_model = YOLO(str(best_weights))

        validation = validation_model.val(
            data=str(data_yaml),
            imgsz=cfg["imgsz"],
            batch=cfg["batch"],
            device=device,
            workers=0,
            plots=False,
            verbose=False,
        )

        metrics = read_segmentation_metrics(validation)

        precision = max(0.0, min(1.0, metrics["precision"]))
        recall = max(0.0, min(1.0, metrics["recall"]))
        map50 = max(0.0, min(1.0, metrics["map50"]))
        map50_95 = max(0.0, min(1.0, metrics["map50_95"]))

        fitness = (
            0.55 * map50_95
            + 0.20 * map50
            + 0.15 * precision
            + 0.10 * recall
        )

        result = {
            "combined_score": float(fitness),
            "segmentation_map50_95": map50_95,
            "segmentation_map50": map50,
            "precision": precision,
            "recall": recall,
            "epochs": float(epochs),
            "training_seconds": float(time.perf_counter() - started),
            "weights": str(best_weights.resolve()),
            "candidate_hash": code_hash,
            "error_count": 0.0,
        }

        cache_file.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )

        print("\nYOLO VALIDATION")
        print(json.dumps(result, indent=2))

        return result

    except Exception as exc:
        result = {
            "combined_score": 0.0,
            "error_count": 1.0,
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(json.dumps(result, indent=2))
        return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="datasets/mtctc_yolo/data.yaml",
    )
    parser.add_argument(
        "--base-model",
        default="yolo11s-seg.pt",
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", default="0")

    args = parser.parse_args()

    os.environ["MTCTC_YOLO_DATA"] = str(
        (ROOT / args.data).resolve()
    )
    os.environ["MTCTC_YOLO_BASE"] = str(
        (ROOT / args.base_model).resolve()
    )
    os.environ["MTCTC_YOLO_EPOCHS"] = str(args.epochs)
    os.environ["MTCTC_YOLO_DEVICE"] = args.device

    try:
        from openevolve import run_evolution
    except ImportError as exc:
        raise SystemExit(
            "OpenEvolve is missing. Install it with: pip install openevolve"
        ) from exc

    output_dir = ROOT / "openevolve_yolo_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = run_evolution(
        initial_program=str(ROOT / "yolo_initial_program.py"),
        evaluator=str(Path(__file__).resolve()),
        config=str(ROOT / "config.yaml"),
        iterations=args.iterations,
        output_dir=str(output_dir),
        cleanup=False,
    )

    print("\n" + "=" * 65)
    print("YOLO EVOLUTION FINISHED")
    print("=" * 65)
    print("Best score:", result.best_score)
    print("Metrics:", json.dumps(result.metrics, indent=2))

    if result.best_code:
        best_program = output_dir / "best_program.py"
        best_program.write_text(result.best_code, encoding="utf-8")

        final_metrics = evaluate(best_program)
        print("\nBEST YOLO CANDIDATE")
        print(json.dumps(final_metrics, indent=2))

        if final_metrics.get("weights"):
            print("\nBest weights:")
            print(final_metrics["weights"])


if __name__ == "__main__":
    main()
