import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from sklearn.metrics import confusion_matrix, classification_report

# ─────────────────────────────────────────────────────────────
# CONFIG — only change these 3 paths
# ─────────────────────────────────────────────────────────────
DATASET_PATH = r"C:\Users\MANGALAM TRIPATHI\Downloads\archive3_extracted\dataset"
OUTPUT_PATH  = r"C:\Users\MANGALAM TRIPATHI\Desktop\Project\dataset_split"
MODEL_SAVE   = r"C:\Users\MANGALAM TRIPATHI\Desktop\Project\ocular_cad_model.keras"

IMG_H      = 256
IMG_W      = 256
BATCH_SIZE = 32
EPOCHS     = 25
AUTOTUNE   = tf.data.AUTOTUNE

# ─────────────────────────────────────────────────────────────
# STEP 1 — VERIFY DATASET EXISTS
# ─────────────────────────────────────────────────────────────
if not os.path.exists(DATASET_PATH):
    print(f"❌ Dataset not found at: {DATASET_PATH}")
    print("   Please update DATASET_PATH in the CONFIG section.")
    exit()

classes_found = [d for d in os.listdir(DATASET_PATH)
                 if os.path.isdir(os.path.join(DATASET_PATH, d))]
print(f"✅ Dataset found! Classes: {classes_found}")

# ─────────────────────────────────────────────────────────────
# STEP 2 — SPLIT DATASET (train 70 / val 20 / test 10)
#           Skipped automatically if split already exists
# ─────────────────────────────────────────────────────────────
if not os.path.exists(OUTPUT_PATH):
    try:
        import splitfolders
    except ImportError:
        print("Installing split-folders...")
        os.system("pip install split-folders")
        import splitfolders

    print("\nSplitting dataset 70/20/10 ...")
    splitfolders.ratio(DATASET_PATH, output=OUTPUT_PATH,
                       seed=42, ratio=(0.7, 0.2, 0.1))
    print("✅ Dataset split complete!")
else:
    print("✅ Dataset split already exists, skipping.")

# ─────────────────────────────────────────────────────────────
# STEP 3 — LOAD DATASETS
# ─────────────────────────────────────────────────────────────
print("\nLoading datasets...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(OUTPUT_PATH, "train"),
    image_size=(IMG_H, IMG_W),
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(OUTPUT_PATH, "val"),
    image_size=(IMG_H, IMG_W),
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(OUTPUT_PATH, "test"),
    image_size=(IMG_H, IMG_W),
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"✅ Classes ({num_classes}): {class_names}")

# ─────────────────────────────────────────────────────────────
# STEP 4 — AUGMENTATION + PREFETCH
# ─────────────────────────────────────────────────────────────
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
], name="augmentation")

train_ds = train_ds.map(
    lambda x, y: (data_augmentation(x, training=True), y),
    num_parallel_calls=AUTOTUNE
).prefetch(buffer_size=AUTOTUNE)

val_ds  = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# ─────────────────────────────────────────────────────────────
# STEP 5 — BUILD MODEL (DenseNet121 + custom classification head)
# ─────────────────────────────────────────────────────────────
print("\nBuilding DenseNet121 model...")

base_model = DenseNet121(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_H, IMG_W, 3)
)

# Fine-tune: freeze all layers except last 40
base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

trainable_count = sum(1 for l in base_model.layers if l.trainable)
print(f"   Trainable layers in base: {trainable_count} / {len(base_model.layers)}")

# Custom classification head
x       = base_model.output
x       = GlobalAveragePooling2D()(x)
x       = layers.BatchNormalization()(x)
x       = Dense(256, activation="relu")(x)
x       = layers.Dropout(0.5)(x)
outputs = Dense(num_classes, activation="softmax")(x)

model = tf.keras.Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ─────────────────────────────────────────────────────────────
# STEP 6 — CALLBACKS
# ─────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(MODEL_SAVE), exist_ok=True)

lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.3, patience=3,
    min_lr=1e-6, verbose=1
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5,
    restore_best_weights=True, verbose=1
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=MODEL_SAVE.replace(".keras", "_best.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ─────────────────────────────────────────────────────────────
# STEP 7 — TRAIN
# ─────────────────────────────────────────────────────────────
print("\nTraining model...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[lr_scheduler, early_stop, checkpoint]
)

# ─────────────────────────────────────────────────────────────
# STEP 8 — EVALUATE ON TEST SET
# ─────────────────────────────────────────────────────────────
print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(test_ds, verbose=1)
print(f"\n✅ Test Accuracy : {test_acc*100:.2f}%")
print(f"✅ Test Loss     : {test_loss:.4f}")

# ─────────────────────────────────────────────────────────────
# STEP 9 — SAVE FINAL MODEL
# ─────────────────────────────────────────────────────────────
model.save(MODEL_SAVE)
print(f"✅ Model saved → {MODEL_SAVE}")

# ─────────────────────────────────────────────────────────────
# STEP 10 — COLLECT PREDICTIONS (shuffle=False for correct alignment)
# ─────────────────────────────────────────────────────────────
print("\nCollecting predictions on test set...")

test_ds_raw = tf.keras.utils.image_dataset_from_directory(
    os.path.join(OUTPUT_PATH, "test"),
    image_size=(IMG_H, IMG_W),
    batch_size=BATCH_SIZE,
    shuffle=False
)

y_true, y_pred_probs = [], []
for images, labels in test_ds_raw:
    preds = model.predict(images, verbose=0)
    y_pred_probs.extend(preds)
    y_true.extend(labels.numpy())

y_true = np.array(y_true)
y_pred = np.argmax(np.array(y_pred_probs), axis=1)

cm          = confusion_matrix(y_true, y_pred)
report_dict = classification_report(
    y_true, y_pred, target_names=class_names, output_dict=True)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# ─────────────────────────────────────────────────────────────
# SHARED STYLE HELPER
# ─────────────────────────────────────────────────────────────
BG_DARK  = "#0a0e1a"
BG_PANEL = "#111827"
BORDER   = "#1e2d45"

def style_ax(ax):
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('white')
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)

epochs_range = range(1, len(history.history['accuracy']) + 1)

# ─────────────────────────────────────────────────────────────
# PLOT 1 — TRAINING CURVES  (Accuracy + Loss)
# ─────────────────────────────────────────────────────────────
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))
fig1.patch.set_facecolor(BG_DARK)
for ax in axes1:
    style_ax(ax)

# Accuracy subplot
axes1[0].fill_between(epochs_range, history.history['accuracy'],
                      alpha=0.12, color='#38bdf8')
axes1[0].fill_between(epochs_range, history.history['val_accuracy'],
                      alpha=0.12, color='#f87171')
axes1[0].plot(epochs_range, history.history['accuracy'],
              color='#38bdf8', linewidth=2.5, marker='o', markersize=4,
              label='Train Accuracy')
axes1[0].plot(epochs_range, history.history['val_accuracy'],
              color='#f87171', linewidth=2.5, marker='s', markersize=4,
              label='Val Accuracy')
axes1[0].axhline(y=test_acc, color='#34d399', linestyle='--', linewidth=1.5,
                 label=f'Test Acc: {test_acc*100:.1f}%')
axes1[0].set_title('Accuracy', fontweight='bold', fontsize=12)
axes1[0].set_xlabel('Epoch')
axes1[0].set_ylabel('Accuracy')
axes1[0].set_ylim(0, 1.08)
axes1[0].legend(facecolor=BORDER, labelcolor='white', fontsize=9)

# Loss subplot
axes1[1].fill_between(epochs_range, history.history['loss'],
                      alpha=0.12, color='#818cf8')
axes1[1].fill_between(epochs_range, history.history['val_loss'],
                      alpha=0.12, color='#fbbf24')
axes1[1].plot(epochs_range, history.history['loss'],
              color='#818cf8', linewidth=2.5, marker='o', markersize=4,
              label='Train Loss')
axes1[1].plot(epochs_range, history.history['val_loss'],
              color='#fbbf24', linewidth=2.5, marker='s', markersize=4,
              label='Val Loss')
axes1[1].axhline(y=test_loss, color='#f87171', linestyle='--', linewidth=1.5,
                 label=f'Test Loss: {test_loss:.3f}')
axes1[1].set_title('Loss', fontweight='bold', fontsize=12)
axes1[1].set_xlabel('Epoch')
axes1[1].set_ylabel('Loss')
axes1[1].legend(facecolor=BORDER, labelcolor='white', fontsize=9)

fig1.suptitle('DenseNet121 — Training History', fontsize=14,
              fontweight='bold', color='white')
plt.tight_layout()
plt.savefig("training_curves.png", dpi=130, bbox_inches='tight', facecolor=BG_DARK)
print("✅ Saved: training_curves.png")
plt.show()

# ─────────────────────────────────────────────────────────────
# PLOT 2 — VALIDATION vs TRAIN ACCURACY  (zoomed + annotated)
# ─────────────────────────────────────────────────────────────
best_val_epoch = int(np.argmax(history.history['val_accuracy']))
best_val_acc   = history.history['val_accuracy'][best_val_epoch]

fig2, ax2 = plt.subplots(figsize=(11, 5))
fig2.patch.set_facecolor(BG_DARK)
style_ax(ax2)

ax2.fill_between(epochs_range, history.history['accuracy'],
                 alpha=0.15, color='#38bdf8')
ax2.fill_between(epochs_range, history.history['val_accuracy'],
                 alpha=0.15, color='#f87171')
ax2.plot(epochs_range, history.history['accuracy'],
         color='#38bdf8', linewidth=2.5, marker='o', markersize=5,
         label='Train Accuracy')
ax2.plot(epochs_range, history.history['val_accuracy'],
         color='#f87171', linewidth=2.5, marker='s', markersize=5,
         label='Validation Accuracy')

# Arrow pointing to best validation epoch
offset_x = min(best_val_epoch + 2, len(list(epochs_range)) - 1)
ax2.annotate(
    f"Best Val: {best_val_acc*100:.2f}%\n(Epoch {best_val_epoch+1})",
    xy=(best_val_epoch + 1, best_val_acc),
    xytext=(offset_x + 1, best_val_acc - 0.08),
    arrowprops=dict(arrowstyle='->', color='#fbbf24', lw=1.8),
    color='#fbbf24', fontsize=9, fontweight='bold'
)

ax2.axhline(y=test_acc, color='#34d399', linestyle='--', linewidth=1.5,
            label=f'Test Accuracy: {test_acc*100:.2f}%')
ax2.set_xlabel('Epoch', fontsize=11)
ax2.set_ylabel('Accuracy', fontsize=11)
ax2.set_title('Train vs Validation Accuracy — DenseNet121',
              color='white', fontsize=13, fontweight='bold', pad=12)
ax2.legend(facecolor=BORDER, labelcolor='white', fontsize=10)
ax2.set_ylim(max(0.3, min(history.history['accuracy']) - 0.05), 1.05)
ax2.set_xticks(list(epochs_range))

plt.tight_layout()
plt.savefig("val_vs_train_accuracy.png", dpi=130, bbox_inches='tight', facecolor=BG_DARK)
print("✅ Saved: val_vs_train_accuracy.png")
plt.show()

# ─────────────────────────────────────────────────────────────
# PLOT 3 — CONFUSION MATRIX  (normalized + raw counts)
# ─────────────────────────────────────────────────────────────
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig3, ax3 = plt.subplots(figsize=(8, 7))
fig3.patch.set_facecolor(BG_DARK)
ax3.set_facecolor(BG_PANEL)

sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=[c.replace("_", "\n") for c in class_names],
    yticklabels=[c.replace("_", "\n") for c in class_names],
    linewidths=0.5,
    linecolor=BORDER,
    ax=ax3,
    cbar_kws={'shrink': 0.8},
    annot_kws={'size': 11, 'weight': 'bold'}
)

# Raw count below each cell value
for i in range(num_classes):
    for j in range(num_classes):
        ax3.text(j + 0.5, i + 0.75, f'n={cm[i, j]}',
                 ha='center', va='center', color='#94a3b8', fontsize=7.5)

ax3.tick_params(colors='white', labelsize=10)
ax3.set_xlabel('Predicted Label', color='#38bdf8', fontsize=11,
               fontweight='bold', labelpad=10)
ax3.set_ylabel('True Label', color='#38bdf8', fontsize=11,
               fontweight='bold', labelpad=10)
ax3.set_title(f'Confusion Matrix (Normalized)\nTest Accuracy: {test_acc*100:.2f}%',
              color='white', fontsize=13, fontweight='bold', pad=12)

cbar = ax3.collections[0].colorbar
cbar.ax.tick_params(colors='white')

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=130, bbox_inches='tight', facecolor=BG_DARK)
print("✅ Saved: confusion_matrix.png")
plt.show()

# ─────────────────────────────────────────────────────────────
# PLOT 4 — PER-CLASS METRICS  (Accuracy / Precision / Recall / F1)
# ─────────────────────────────────────────────────────────────
per_class_acc = cm.diagonal() / cm.sum(axis=1)
per_class_f1  = [report_dict[c]['f1-score']  for c in class_names]
per_class_pre = [report_dict[c]['precision']  for c in class_names]
per_class_rec = [report_dict[c]['recall']     for c in class_names]

x_pos = np.arange(num_classes)
width = 0.2

fig4, ax4 = plt.subplots(figsize=(13, 6))
fig4.patch.set_facecolor(BG_DARK)
style_ax(ax4)

b1 = ax4.bar(x_pos - 1.5*width, per_class_acc, width,
             label='Accuracy',  color='#38bdf8', alpha=0.92)
b2 = ax4.bar(x_pos - 0.5*width, per_class_pre, width,
             label='Precision', color='#818cf8', alpha=0.92)
b3 = ax4.bar(x_pos + 0.5*width, per_class_rec, width,
             label='Recall',    color='#fbbf24', alpha=0.92)
b4 = ax4.bar(x_pos + 1.5*width, per_class_f1,  width,
             label='F1-Score',  color='#34d399', alpha=0.92)

for bars in [b1, b2, b3, b4]:
    for bar in bars:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.008,
                 f'{h:.2f}', ha='center', va='bottom',
                 color='white', fontsize=8, fontweight='bold')

ax4.axhline(y=test_acc, color='#f87171', linestyle='--', linewidth=1.5,
            label=f'Overall Test Acc: {test_acc*100:.1f}%')
ax4.set_xticks(x_pos)
ax4.set_xticklabels([c.replace("_", "\n") for c in class_names],
                     color='white', fontsize=10)
ax4.set_ylim(0, 1.15)
ax4.set_ylabel('Score', color='white', fontsize=11)
ax4.set_title('Per-Class Performance Metrics — DenseNet121',
              color='white', fontsize=13, fontweight='bold', pad=12)
ax4.legend(facecolor=BORDER, labelcolor='white', fontsize=9, loc='lower right')

plt.tight_layout()
plt.savefig("per_class_metrics.png", dpi=130, bbox_inches='tight', facecolor=BG_DARK)
print("✅ Saved: per_class_metrics.png")
plt.show()

# ─────────────────────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  ✅ ALL DONE!")
print("="*55)
print(f"  Test Accuracy : {test_acc*100:.2f}%")
print(f"  Test Loss     : {test_loss:.4f}")
print(f"  Best Val Acc  : {best_val_acc*100:.2f}% (Epoch {best_val_epoch+1})")
print("="*55)
print("Saved files:")
print("  → training_curves.png")
print("  → val_vs_train_accuracy.png")
print("  → confusion_matrix.png")
print("  → per_class_metrics.png")
print(f"  → {MODEL_SAVE}")
print(f"  → {MODEL_SAVE.replace('.keras', '_best.keras')}")
print("="*55)