import sys
import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_SIZE = (128, 128)

def preprocess_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image: {path}")
    img = cv2.resize(img, IMG_SIZE)
    img = img / 255.0
    img = img.reshape(1, IMG_SIZE[0], IMG_SIZE[1], 1)
    return img

def predict(image_path):
    # Load the trained model
    model = load_model('models/best_model.keras')

    # Preprocess the image
    img = preprocess_image(image_path)

    # Predict
    prediction = model.predict(img, verbose=0)[0][0]

    label = "GENUINE" if prediction >= 0.5 else "FORGED"
    confidence = prediction if prediction >= 0.5 else 1 - prediction

    print(f"\nImage: {image_path}")
    print(f"Result: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")
    return label, confidence

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <path_to_signature_image>")
        print("Example: python src/predict.py data/signatures/full_org/original_1_1.png")
        sys.exit(1)

    image_path = sys.argv[1]
    predict(image_path)