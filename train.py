import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
# Define parameters
base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(base_dir, "dataset")

img_size = (224, 224)
batch_size = 32
epochs = 25

print(f"Dataset directory: {dataset_dir}")
print("Initializing data generators with 80/20 train/val split...")

datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

target_classes = ['incorrect_mask', 'mask', 'no_mask']

train_generator = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    classes=target_classes,
    subset='training'
)

val_generator = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    classes=target_classes,
    subset='validation'
)

print(f"Classes mapping: {train_generator.class_indices}")

print("Building MobileNetV2 model...")
base_model = MobileNetV2(
    weights='imagenet', 
    include_top=False, 
    input_shape=(img_size[0], img_size[1], 3)
)

base_model.trainable = True

# Freeze the first 100 layers and fine-tune the rest
for layer in base_model.layers[:100]:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(3, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

import numpy as np

# Compute class weights automatically to balance the training
total = train_generator.samples
class_weight = {}
for i in range(len(target_classes)):
    count = np.sum(train_generator.classes == i)
    class_weight[i] = (1 / count) * (total / float(len(target_classes))) if count > 0 else 1.0

print(f"Computed class weights: {class_weight}")

print("\nStarting training for up to 25 epochs...")
model_path = os.path.join(base_dir, "mask_classifier.h5")

checkpoint = ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
early_stop = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1)

history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator,
    class_weight=class_weight,
    callbacks=[checkpoint, early_stop]
)

print(f"\nBest model saved to {model_path}")

val_acc = history.history['val_accuracy'][-1]
train_acc = history.history['accuracy'][-1]
print("\n--- Training Completed ---")
print(f"Final Training Accuracy:   {train_acc * 100:.2f}%")
print(f"Final Validation Accuracy: {val_acc * 100:.2f}%")
