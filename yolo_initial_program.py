from __future__ import annotations


# EVOLVE-BLOCK-START

def get_config():
    return {
        "imgsz": 640,
        "batch": 8,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,

        "hsv_h": 0.015,
        "hsv_s": 0.70,
        "hsv_v": 0.40,

        "degrees": 10.0,
        "translate": 0.10,
        "scale": 0.50,
        "fliplr": 0.50,

        "mosaic": 1.0,
        "close_mosaic": 5,
        "patience": 8,
    }

# EVOLVE-BLOCK-END
