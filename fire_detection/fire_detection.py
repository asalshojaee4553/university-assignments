import sys
from pathlib import Path

import cv2
import numpy as np


def detect_fire(input_path: str, output_path: str) -> int:
    image = cv2.imread(input_path)
    if image is None:
        raise FileNotFoundError(input_path)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_fire = np.array([0, 100, 120], dtype=np.uint8)
    upper_fire = np.array([45, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_fire, upper_fire)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fire_regions = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 300:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        cv2.rectangle(image, (x, y), (x + width, y + height), (0, 0, 255), 2)
        cv2.putText(
            image,
            "Fire",
            (x, max(25, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
        fire_regions += 1

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(output_path, image):
        raise IOError(output_path)
    return fire_regions


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("python fire_detection.py input.jpg output.jpg")
        sys.exit(1)
    print(f"fire_regions={detect_fire(sys.argv[1], sys.argv[2])}")
