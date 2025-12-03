import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt
import os

print("🚀 Simple & Effective DeepFake Detection Training...")

# Path dataset
DATASET_PATH = '../real_and_fake_face_detection/real_and_fake_face'

# Cek dataset
print(f"\n📁 Checking dataset at: {DATASET_PATH}")
if os.path.exists(DATASET_PATH):
    for folder in ['training_real', 'training_fake']:
        folder_path = os.path.join(DATASET_PATH, folder)
        if os.path.exists(folder_path):
            count = len([f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
            print(f"  ✅ {folder}: {count} images")

# Konfigurasi
BATCH_SIZE = 16  # Lebih besar untuk stabilitas
IMG_SIZE = 96    # Lebih kecil untuk efisiensi

# Data Augmentation - AGRESIF untuk generalisasi
print("\n📦 Setting up aggressive data augmentation...")
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    validation_split=0.2
)

# Load data
print("📂 Loading data...")
train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    shuffle=True
)

validation_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

print(f"\n📊 Dataset Summary:")
print(f"  Training samples: {train_generator.samples}")
print(f"  Validation samples: {validation_generator.samples}")
print(f"  Classes: {train_generator.class_indices}")

# Build SIMPLE model dengan MobileNetV2 (lebih ringan, lebih efektif)
print("\n🏗️ Building MobileNetV2 model...")
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))

# Unfreeze semua layers kecuali beberapa layer awal
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False

# Simple classifier
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu')(x)  # Lebih sederhana
x = Dropout(0.3)(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Compile dengan learning rate optimal
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),  # Sweet spot
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print(f"\n📋 Model Summary:")
print(f"  Total parameters: {model.count_params():,}")

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        'best_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
]

# Training
print("\n🎓 Starting training...")
print("⏳ Target: 90%+ accuracy\n")

history = model.fit(
    train_generator,
    epochs=100,  # Banyak tapi ada early stopping
    validation_data=validation_generator,
    callbacks=callbacks,
    verbose=1
)

# Save final model
print("\n💾 Saving final model...")
model.save('deepfake_detection_model.h5')
print("✅ Model saved!")

# Results
final_train_acc = max(history.history['accuracy']) * 100
final_val_acc = max(history.history['val_accuracy']) * 100

print(f"\n📈 Training Results:")
print(f"  Best Training Accuracy: {final_train_acc:.2f}%")
print(f"  Best Validation Accuracy: {final_val_acc:.2f}%")

# Plot
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
plt.title(f'Model Accuracy (Best: {final_val_acc:.1f}%)', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300)
print("📊 Training plot saved!")

if final_val_acc >= 90:
    print("\n🎉 SUCCESS! Akurasi mencapai 90%+ ✅")
elif final_val_acc >= 85:
    print("\n✅ Good! Akurasi di atas 85%")
else:
    print("\n⚠️ Akurasi masih perlu ditingkatkan")

print("\n📌 Next: py -3.11 -m streamlit run app.py")
