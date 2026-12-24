import sys
from pathlib import Path

import cv2


def detect_eyes(input_path: str, output_path: str) -> int:
    image = cv2.imread(input_path)
    if image is None:
        raise FileNotFoundError(f"تصویر پیدا نشد: {input_path}")

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    faces = face_detector.detectMultiScale(gray_image, 1.1, 5)
    eye_count = 0

    for x, y, width, height in faces:
        cv2.rectangle(image, (x, y), (x + width, y + height), (255, 0, 0), 2)
        face_gray = gray_image[y:y + height, x:x + width]
        face_color = image[y:y + height, x:x + width]
        eyes = eye_detector.detectMultiScale(face_gray, 1.1, 5)

        for eye_x, eye_y, eye_width, eye_height in eyes:
            cv2.rectangle(
                face_color,
                (eye_x, eye_y),
                (eye_x + eye_width, eye_y + eye_height),
                (0, 255, 0),
                2,
            )
            eye_count += 1

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(output_path, image):
        raise IOError(f"ذخیره تصویر انجام نشد: {output_path}")

    return eye_count


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("نحوه اجرا: python eye_detection.py input.jpg output.jpg")
        sys.exit(1)

    count = detect_eyes(sys.argv[1], sys.argv[2])
    print(f"تعداد چشم‌های شناسایی‌شده: {count}")
