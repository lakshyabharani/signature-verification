import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# Configuration
IMG_SIZE = (128, 128)  # resize all images to 128x128
DATA_DIR = "data/signatures"
GENUINE_DIR = os.path.join(DATA_DIR, "full_org")
FORGED_DIR = os.path.join(DATA_DIR, "full_forg")

def load_images(folder, label):
    images = []
    labels = []
    for filename in os.listdir(folder):
        if filename.endswith(".png"):
            path = os.path.join(folder, filename)
            # Load as grayscale — color doesn't matter for signatures
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, IMG_SIZE)
                images.append(img)
                labels.append(label)
    return images, labels

def load_dataset():
    print("Loading genuine signatures...")
    genuine_imgs, genuine_labels = load_images(GENUINE_DIR, label=1)
    print(f"  Loaded {len(genuine_imgs)} genuine signatures")

    print("Loading forged signatures...")
    forged_imgs, forged_labels = load_images(FORGED_DIR, label=0)
    print(f"  Loaded {len(forged_imgs)} forged signatures")

    # Combine and convert to numpy arrays
    X = np.array(genuine_imgs + forged_imgs)
    y = np.array(genuine_labels + forged_labels)

    # Normalize pixel values from 0-255 to 0-1
    X = X / 255.0

    # Reshape for CNN input — (samples, height, width, channels)
    X = X.reshape(-1, IMG_SIZE[0], IMG_SIZE[1], 1)

    print(f"\nTotal dataset: {len(X)} images")
    print(f"Shape: {X.shape}")

    # Split into 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set: {len(X_train)} | Test set: {len(X_test)}")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    load_dataset()