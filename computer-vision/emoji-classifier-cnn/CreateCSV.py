import argparse
import os
from typing import List

import imageio.v2 as imageio
import numpy as np
import pandas as pd


def build_csv(root: str, output_csv: str, exts: List[str] = None) -> None:
    if exts is None:
        exts = [".jpg", ".jpeg", ".png"]
    rows = []
    for directory, _, files in os.walk(root):
        label = os.path.basename(directory)
        if not label.isdigit():
            continue
        for file in files:
            if os.path.splitext(file)[1].lower() not in exts:
                continue
            path = os.path.join(directory, file)
            try:
                im = imageio.imread(path)
            except Exception:
                continue
            value = im.flatten()
            row = np.hstack((int(label), value))
            rows.append(row)

    if not rows:
        raise RuntimeError(f"No images found under {root}")

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(output_csv, header=False, index=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Create flattened image CSV from gesture folders")
    parser.add_argument("--root", default="./gestures", help="Root directory containing class folders (0..N)")
    parser.add_argument("--output", default="train_foo.csv", help="Output CSV file path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_csv(args.root, args.output)
