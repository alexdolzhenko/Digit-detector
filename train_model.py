import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np

# --- Configuration ---
MODEL_PATH = 'mnist_model.h5'
IMG_SIZE = 28  # MNIST image size is 28x28


def train_and_save_model(path=MODEL_PATH):
    """
    Trains a robust CNN on the MNIST dataset using Data Augmentation.
    This significantly improves accuracy on real-world handwritten digits.

    NOTE: This script ONLY trains the brain of the AI.
    If your app is not finding all numbers in a photo (e.g. only detecting 1 out of 20),
    that is an issue with 'modern_digit_app.py' (the detection logic), not this training script.
    """
    print("Starting model training and saving...")

    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Preprocessing
    # 1. Reshape data for CNN: (samples, height, width, channels)
    x_train = x_train.reshape(-1, IMG_SIZE, IMG_SIZE, 1).astype('float32')
    x_test = x_test.reshape(-1, IMG_SIZE, IMG_SIZE, 1).astype('float32')

    # 2. Normalize pixel values to 0-1
    x_train /= 255.0
    x_test /= 255.0

    # 3. Convert labels to one-hot encoding
    y_train = tf.keras.utils.to_categorical(y_train, num_classes=10)
    y_test = tf.keras.utils.to_categorical(y_test, num_classes=10)

    # --- KEY IMPROVEMENT: Data Augmentation ---
    # This generates "imperfect" versions of the numbers (rotated, zoomed, shifted)
    # during training so the model learns to handle your real-world handwriting.
    datagen = ImageDataGenerator(
        rotation_range=12,  # Rotate image slightly (up to 12 degrees)
        zoom_range=0.12,  # Zoom in/out slightly
        width_shift_range=0.12,  # Shift left/right
        height_shift_range=0.12  # Shift up/down
    )
    datagen.fit(x_train)

    # Build the CNN model (Slightly improved architecture)
    model = Sequential([
        # First Conv layer
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),  # Helps training stability
        MaxPooling2D(pool_size=(2, 2)),

        # Second Conv layer
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Classifier
        Flatten(),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])

    # Compile the model
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # Define the Early Stopping callback
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,  # Wait a bit longer since augmentation makes learning noisier
        restore_best_weights=True
    )

    print("Training model with Data Augmentation (this will take a few minutes)...")

    # Train the model using the data generator
    model.fit(datagen.flow(x_train, y_train, batch_size=128),
              epochs=30,  # Augmented data needs more epochs to learn
              validation_data=(x_test, y_test),
              callbacks=[early_stop])

    # Save the model
    model.save(path)
    print(f"\nModel successfully trained and saved to {path}")
    print("Run the app again. The warning is normal and can be ignored.")


if __name__ == '__main__':
    train_and_save_model()