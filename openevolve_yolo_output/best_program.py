from __future__ import annotations


# EVOLVE-BLOCK-START

def get_config():
    return {
        "imgsz": 640,
        "batch": 8,
        "epochs": 50,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "optimizer": "SGD",
        "lr0": 0.01,
        "lrf": 0.01,

        "hsv_h": 0.015,
        "hsv_s": 0.80,
        "hsv_v": 0.50,

        "degrees": 10.0,
        "translate": 0.10,
        "scale": 0.50,
        "fliplr": 0.50,
        "mixup": 0.15,

        "mosaic": 1.0,
        "close_mosaic": 10,
        "patience": 8,
    }

# EVOLVE-BLOCK-END
