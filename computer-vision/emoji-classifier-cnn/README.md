# CNN Emojinator

A simple CNN-based hand gesture recognizer that overlays corresponding emoji stickers on webcam feed.

## Setup

- Create and activate a virtual environment (recommended).
- Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Note: On Apple Silicon, you may prefer `tensorflow-macos` and `tensorflow-metal` instead of `tensorflow`.

## Data Collection

Capture gesture images into class folders under `gestures/`.

```bash
python CreateGestures.py 3 --total 1200 --camera 0
```

- Press `c` to toggle capturing; `q` or `Esc` to quit.
- Images save into `gestures/3/` as 50x50 grayscale masks.

Repeat for each class id (0..N) to collect data.

## Build Training CSV

Flatten images into a CSV where the first column is the class id and the remaining columns are pixels.

```bash
python CreateCSV.py --root ./gestures --output train_foo.csv
```

## Train the Model

Train a small CNN and save the best model to `handEmo.h5`.

```bash
python model.py --csv train_foo.csv --out handEmo.h5 --epochs 10 --batch 64 --split 12000
```

- Adjust `--split` depending on dataset size.

## Run the Application

Overlay predicted emoji live from the webcam.

```bash
python application.py --model handEmo.h5 --emojis hand_emo --camera 0
```

- Emoji PNGs must be named `0.png`, `1.png`, ..., matching class indices.

## Repository Layout

- `CreateGestures.py`: Capture and save ROI thresholded images per class.
- `CreateCSV.py`: Create training CSV from `gestures/`.
- `model.py`: Train CNN and export `.h5` model.
- `application.py`: Webcam app that overlays the predicted emoji.
- `hand_emo/`: Emoji PNGs with alpha channel; filenames are class indices.
- `gestures/`: Collected training images per class.

## Troubleshooting

- If the webcam fails to open, try `--camera 1` or another index.
- If TensorFlow installation fails on macOS/Apple Silicon, use `tensorflow-macos` and `tensorflow-metal`.
- Ensure OpenCV can access your camera (grant permissions in macOS Privacy settings).
