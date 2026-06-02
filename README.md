# Signature Verification System

A deep learning system that detects forged signatures using a Convolutional Neural Network (CNN) trained on the CEDAR signature dataset. The model classifies a signature as **genuine** or **forged** with high confidence.

## Results

| Metric | Score |
|--------|-------|
| Test Accuracy | 100% |
| Test Loss | 0.0000 |
| Training Epochs | 16 (early stopping) |
| Dataset Size | 2,640 images |

## Dataset

Uses the [CEDAR Signature Dataset](https://www.kaggle.com/datasets/shreelakshmigp/cedardataset) — 1,320 genuine and 1,320 forged signatures collected from 55 individuals.

- `full_org/` — genuine signatures
- `full_forg/` — forged signatures

## Model Architecture

A 3-block CNN built with TensorFlow/Keras:

| Layer | Output Shape | Parameters |
|-------|-------------|------------|
| Conv2D(32) + BatchNorm + MaxPool | 63x63x32 | 128 |
| Conv2D(64) + BatchNorm + MaxPool | 30x30x64 | 18,496 |
| Conv2D(128) + BatchNorm + MaxPool | 14x14x128 | 73,856 |
| Dense(256) + Dropout(0.5) | 256 | 6,422,784 |
| Dense(1, sigmoid) | 1 | 257 |

**Total parameters:** 6,516,609 (24.86 MB)

## Project Structure

```
signature-verification/
├── src/
│   ├── preprocess.py    # Image loading, resizing, normalization
│   ├── model.py         # CNN architecture definition
│   ├── train.py         # Training loop with early stopping
│   └── predict.py       # Run inference on a single image
├── models/
│   └── training_history.png     # Accuracy/loss training curves
├── data/                # CEDAR dataset (not committed — download separately)
├── requirements.txt
└── README.md
```

## Setup & Usage

### 1 — Clone the repo

```bash
git clone https://github.com/lakshyabharani/signature-verification.git
cd signature-verification
```

### 2 — Create virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Download the dataset

Download from [Kaggle](https://www.kaggle.com/datasets/shreelakshmigp/cedardataset) and place it so the structure looks like:

```
data/
└── signatures/
    ├── full_org/      # genuine signatures
    └── full_forg/     # forged signatures
```

### 5 — Train the model

```bash
python src/train.py
```

Training runs for up to 30 epochs with early stopping. The best model is saved automatically to `models/best_model.keras`.

### 6 — Run inference on a signature

```bash
python src/predict.py <path_to_image>
```

#### Example

```bash
# Test a genuine signature
python src/predict.py data/signatures/full_org/original_1_1.png

# Test a forged signature
python src/predict.py data/signatures/full_forg/forgeries_1_1.png
```

#### Output

```
Image: data/signatures/full_org/original_1_1.png
Result:  GENUINE
Confidence: 100.00%

Image: data/signatures/full_forg/forgeries_1_1.png
Result:  FORGED
Confidence: 100.00%
```

## How It Works

1. **Preprocessing** — Each signature image is converted to grayscale, resized to 128×128 pixels, and normalized to [0, 1]
2. **Training** — The CNN learns to distinguish genuine from forged signatures through 3 convolutional blocks that extract increasingly complex features
3. **Early Stopping** — Training stops automatically when validation loss stops improving, preventing overfitting
4. **Inference** — Given a new signature image, the model outputs a probability score — above 0.5 is genuine, below is forged

## Tech Stack

- **Python** 3.12
- **TensorFlow / Keras** — CNN model and training
- **OpenCV** — Image loading and preprocessing
- **scikit-learn** — Train/test splitting
- **NumPy** — Array operations
- **Matplotlib** — Training history visualization

## Author

**Lakshya Bharani**
[LinkedIn](https://www.linkedin.com/in/lakshya-bharani) · [GitHub](https://github.com/lakshyabharani) · [Portfolio](https://lakshyabharani.github.io)