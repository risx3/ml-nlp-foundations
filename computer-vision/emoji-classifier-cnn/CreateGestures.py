import argparse
import os

import cv2
import numpy as np


IMAGE_X, IMAGE_Y = 50, 50


def create_folder(folder_name: str) -> None:
    if not os.path.exists(folder_name):
        os.makedirs(folder_name, exist_ok=True)


def store_images(g_id: int, total_pics: int = 1200, camera_index: int = 0) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")

    x, y, w, h = 300, 50, 350, 350
    save_dir = os.path.join("gestures", str(g_id))
    create_folder(save_dir)

    pic_no = 0
    capturing = False
    frames = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            mask2 = cv2.inRange(hsv, np.array([2, 50, 60]), np.array([25, 150, 255]))
            res = cv2.bitwise_and(frame, frame, mask=mask2)
            gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
            median = cv2.GaussianBlur(gray, (5, 5), 0)

            kernel_square = np.ones((5, 5), np.uint8)
            dilation = cv2.dilate(median, kernel_square, iterations=2)
            opening = cv2.morphologyEx(dilation, cv2.MORPH_CLOSE, kernel_square)

            _, thresh = cv2.threshold(opening, 30, 255, cv2.THRESH_BINARY)
            roi = thresh[y:y + h, x:x + w]
            contours = cv2.findContours(roi.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[0]
            if contours:
                contour = max(contours, key=cv2.contourArea)
                if cv2.contourArea(contour) > 10000 and frames > 50 and capturing:
                    x1, y1, w1, h1 = cv2.boundingRect(contour)
                    pic_no += 1
                    save_img = roi[y1:y1 + h1, x1:x1 + w1]
                    if w1 > h1:
                        pad = int((w1 - h1) / 2)
                        save_img = cv2.copyMakeBorder(save_img, pad, pad, 0, 0, cv2.BORDER_CONSTANT, (0, 0, 0))
                    elif h1 > w1:
                        pad = int((h1 - w1) / 2)
                        save_img = cv2.copyMakeBorder(save_img, 0, 0, pad, pad, cv2.BORDER_CONSTANT, (0, 0, 0))
                    save_img = cv2.resize(save_img, (IMAGE_X, IMAGE_Y))
                    cv2.putText(frame, "Capturing...", (30, 60), cv2.FONT_HERSHEY_TRIPLEX, 2, (127, 255, 255))
                    cv2.imwrite(os.path.join(save_dir, f"{pic_no}.jpg"), save_img)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, str(pic_no), (30, 400), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (127, 127, 255))
            cv2.imshow("Capturing gesture", frame)
            cv2.imshow("thresh", roi)
            keypress = cv2.waitKey(1) & 0xFF
            if keypress == ord('c'):
                capturing = not capturing
                if not capturing:
                    frames = 0
            if capturing:
                frames += 1
            if keypress in (27, ord('q')) or pic_no >= total_pics:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Capture hand gesture images into class folder")
    parser.add_argument("g_id", type=int, help="Gesture class id (integer)")
    parser.add_argument("--total", type=int, default=1200, help="Total images to capture")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    store_images(args.g_id, args.total, args.camera)
