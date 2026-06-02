from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout, BatchNormalization
)

def build_model(input_shape=(128, 128, 1)):
    model = Sequential([

        # Block 1 — detect basic edges and lines
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Block 2 — detect more complex patterns
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Block 3 — detect high-level signature features
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Flatten and classify
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),  # randomly drops 50% of neurons to prevent overfitting
        Dense(1, activation='sigmoid')  # output: 0=forged, 1=genuine
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

if __name__ == "__main__":
    model = build_model()
    model.summary()