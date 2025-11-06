
## training script (set ups of this file is most important to analyze the image);
# src/train.py

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from model import build_simple_cnn


# Config
BATCH_SIZE = 64
EPOCHS = 50        ## useful to get the exact label , more epochs means more accuracy and low latency;;
IMG_SIZE = (32, 32)
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def train_on_keras_dataset(dataset_name="cifar10"):   ## our dataset we have choose here is "CIGAR10"
    if dataset_name == "cifar10":
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        x = np.vstack([x_train, x_test])
        y = np.vstack([y_train, y_test]).squeeze()
    elif dataset_name == "fashion_mnist":
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
        x = np.vstack([x_train, x_test])
        # fashion_mnist is grayscale: add channel dim and resize
        x = np.expand_dims(x, -1)
        # resize to IMG_SIZE
        x = tf.image.resize(x, IMG_SIZE).numpy()
        y = np.hstack([y_train, y_test]).squeeze()
    else:
        raise ValueError("Only cifar10 or fashion_mnist supported here.")


 # Shuffle & split (70/15/15)

    num = len(x)
    idx = np.arange(num)
    np.random.seed(123)
    np.random.shuffle(idx)
    x, y = x[idx], y[idx]
    n_train = int(0.70 * num)
    n_val = int(0.15 * num)
    x_train, y_train = x[:n_train], y[:n_train]
    x_val, y_val = x[n_train:n_train+n_val], y[n_train:n_train+n_val]
    x_test, y_test = x[n_train+n_val:], y[n_train+n_val:]


##Normalization

    x_train = x_train.astype("float32") / 255.0
    x_val = x_val.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0


## Data augmentation

    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )
    datagen.fit(x_train)

    num_classes = len(np.unique(y_train))
    if x_train.shape[-1] == 1:
        input_shape = IMG_SIZE + (1,)
    else:
        input_shape = IMG_SIZE + (x_train.shape[-1],)

    model = build_simple_cnn(input_shape=input_shape, num_classes=num_classes)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4),
        ModelCheckpoint(os.path.join(MODEL_DIR, "best_model.keras"), save_best_only=True, monitor='val_loss')
    ]

    steps_per_epoch = max(1, len(x_train) // BATCH_SIZE)
    history = model.fit(datagen.flow(x_train, y_train, batch_size=BATCH_SIZE),
                        validation_data=(x_val, y_val),
                        epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
                        callbacks=callbacks)


## Save final model in Keras v3 .keras format

    model.save(os.path.join(MODEL_DIR, "final_model.keras"))
    return model, history, (x_test, y_test)

if __name__ == "__main__":
    model, history, test_data = train_on_keras_dataset("cifar10")
