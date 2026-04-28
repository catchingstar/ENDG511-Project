"""Visualization helpers for wildfire focus mode (red focus box + HUD)."""

from __future__ import annotations

import cv2
import numpy as np


def draw_debug_ui(frame, mode, confidence, bbox=None):
    color = (0, 255, 0) if mode == "Early Exit" else (0, 165, 255)
    cv2.rectangle(frame, (0, 0), (250, 80), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"MODE: {mode}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )
    cv2.putText(
        frame,
        f"CONF: {confidence:.2f}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
    )

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            frame,
            "FOCUS AREA",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
    return frame


def _main() -> None:
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    draw_debug_ui(img, "Deep Focus", 0.71, bbox=(40, 50, 200, 180))
    print("visualizer smoke OK; frame shape:", img.shape)


if __name__ == "__main__":
    _main()
