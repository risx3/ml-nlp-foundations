import argparse
import os

import numpy as np
import pandas as pd
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical


def load_dataset(csv_path: str, image_size: int = 50):
    data = pd.read_csv(csv_path, header=None).values
    np.random.shuffle(data)
    X = data[:, 1: (image_size * image_size + 1)]
    y = data[:, 0].astype(int)

    X = X / 255.0
    X = X.reshape(X.shape[0], image_size, image_size, 1)
    return X, y


def train_test_split(X, y, split: int = 12000):
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    return X_train, X_test, y_train, y_test


def build_model(image_x: int, image_y: int, num_classes: int) -> Sequential:
    model = Sequential()
    model.add(Conv2D(32, (5, 5), input_shape=(image_x, image_y, 1), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same'))
    model.add(Conv2D(64, (5, 5), activation='relu'))
    model.add(MaxPooling2D(pool_size=(5, 5), strides=(5, 5), padding='same'))
    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model


def main(csv_path: str, output_model: str, epochs: int, batch_size: int, split: int):
    image_x = 50
    image_y = 50
    X, y = load_dataset(csv_path, image_x)
    X_train, X_test, y_train, y_test = train_test_split(X, y, split=split)
    num_classes = int(y.max()) + 1
    y_train_cat = to_categorical(y_train, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)

    print(f"number of training examples = {X_train.shape[0]}")
    print(f"number of test examples = {X_test.shape[0]}")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"num_classes: {num_classes}")

    model = build_model(image_x, image_y, num_classes)
    checkpoint = ModelCheckpoint(output_model, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    model.fit(X_train, y_train_cat, validation_data=(X_test, y_test_cat), epochs=epochs, batch_size=batch_size, callbacks=[checkpoint])
    scores = model.evaluate(X_test, y_test_cat, verbose=0)
    print("CNN Error: %.2f%%" % (100 - scores[1] * 100))
    model.save(output_model)


def parse_args():
    parser = argparse.ArgumentParser(description="Train CNN for hand emoji classification")
    parser.add_argument("--csv", default="train_foo.csv", help="Path to training CSV")
    parser.add_argument("--out", default="handEmo.h5", help="Output model filepath (.h5)")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    parser.add_argument("--split", type=int, default=12000, help="Train/Test split index")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.csv, args.out, args.epochs, args.batch, args.split)
