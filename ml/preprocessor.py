
import cv2
import numpy as np


def preprocess_frame(frame_path, image_size=(224, 224)):
    image = cv2.imread(frame_path)

    if image is None:
        raise ValueError("Unable to read image")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = cv2.resize(image, image_size)

    image = image.astype(np.float32) / 255.0

    return image


def preprocess_frames(frame_paths):
    processed_frames = []

    for path in frame_paths:
        image = preprocess_frame(path)
        processed_frames.append(image)

    return np.array(processed_frames)
