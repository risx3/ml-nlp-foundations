import argparse
import os
from typing import Dict

import cv2
import numpy as np
from tensorflow.keras.models import load_model


IMAGE_X = 50
IMAGE_Y = 50


def get_emojis(emojis_folder: str) -> Dict[int, np.ndarray]:
    files = [f for f in os.listdir(emojis_folder) if f.endswith('.png')]
    mapping: Dict[int, np.ndarray] = {}
    for f in files:
        try:
            idx = int(os.path.splitext(f)[0])
        except ValueError:
            continue
        img = cv2.imread(os.path.join(emojis_folder, f), cv2.IMREAD_UNCHANGED)
        if img is not None:
            mapping[idx] = img
    return mapping


def keras_process_image(img: np.ndarray) -> np.ndarray:
    img = cv2.resize(img, (IMAGE_X, IMAGE_Y))
    img = np.array(img, dtype=np.float32)
    img = np.reshape(img, (-1, IMAGE_X, IMAGE_Y, 1))
    return img


def keras_predict(model, image: np.ndarray):
    processed = keras_process_image(image)
    pred_probab = model.predict(processed, verbose=0)[0]
    pred_class = int(np.argmax(pred_probab))
    return float(np.max(pred_probab)), pred_class


def overlay(image: np.ndarray, emoji: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    emoji = cv2.resize(emoji, (w, h))
    try:
        image[y:y + h, x:x + w] = blend_transparent(image[y:y + h, x:x + w], emoji)
    except Exception:
        pass
    return image


def blend_transparent(face_img: np.ndarray, overlay_t_img: np.ndarray) -> np.ndarray:
    overlay_img = overlay_t_img[:, :, :3]
    overlay_mask = overlay_t_img[:, :, 3:]
    background_mask = 255 - overlay_mask
    overlay_mask = cv2.cvtColor(overlay_mask, cv2.COLOR_GRAY2BGR)
    background_mask = cv2.cvtColor(background_mask, cv2.COLOR_GRAY2BGR)
    face_part = (face_img * (1 / 255.0)) * (background_mask * (1 / 255.0))
    overlay_part = (overlay_img * (1 / 255.0)) * (overlay_mask * (1 / 255.0))
    return np.uint8(cv2.addWeighted(face_part, 255.0, overlay_part, 255.0, 0.0))


def run(camera_index: int, model_path: str, emojis_dir: str) -> None:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    emojis = get_emojis(emojis_dir)
    if not emojis:
        raise FileNotFoundError(f"No emoji PNGs found in {emojis_dir}")
    model = load_model(model_path)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")

    roi_x, roi_y, roi_w, roi_h = 300, 50, 350, 350
    try:
        while cap.isOpened():
            ret, img = cap.read()
            if not ret:
                continue
            img = cv2.flip(img, 1)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask2 = cv2.inRange(hsv, np.array([2, 50, 60]), np.array([25, 150, 255]))
            res = cv2.bitwise_and(img, img, mask=mask2)
            gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
            median = cv2.GaussianBlur(gray, (5, 5), 0)

            kernel_square = np.ones((5, 5), np.uint8)
            dilation = cv2.dilate(median, kernel_square, iterations=2)
            opening = cv2.morphologyEx(dilation, cv2.MORPH_CLOSE, kernel_square)
            _, thresh = cv2.threshold(opening, 30, 255, cv2.THRESH_BINARY)

            roi = thresh[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]
            contours = cv2.findContours(roi.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[0]
            if contours:
                contour = max(contours, key=cv2.contourArea)
                if cv2.contourArea(contour) > 2500:
                    x1, y1, w1, h1 = cv2.boundingRect(contour)
                    new_image = roi[y1:y1 + h1, x1:x1 + w1]
                    new_image = cv2.resize(new_image, (IMAGE_X, IMAGE_Y))
                    pred_probab, pred_class = keras_predict(model, new_image)
                    if pred_class in emojis:
                        img = overlay(img, emojis[pred_class], 400, 250, 90, 90)

            cv2.rectangle(img, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (0, 255, 0), 2)
            cv2.imshow("Frame", img)
            cv2.imshow("Contours", roi)
            k = cv2.waitKey(10) & 0xFF
            if k in (27, ord('q')):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Hand Emoji Overlay Application")
    parser.add_argument("--model", default="handEmo.h5", help="Path to Keras model (.h5)")
    parser.add_argument("--emojis", default="hand_emo", help="Folder containing class-indexed PNG emojis")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.camera, args.model, args.emojis)
