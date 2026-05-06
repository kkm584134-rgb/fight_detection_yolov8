import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import os

# ---------------- CONFIG ----------------
MODEL_PATH = "models/fight_detector.tflite"
IMAGE_PATH = "uploads/fight.png"   # change if needed
INPUT_SIZE = 320
CONF_THRESHOLD = 0.5
# ----------------------------------------

# Check files
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

print("Using TensorFlow version:", tf.__version__)
print("Loading model:", MODEL_PATH)

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Load and preprocess image
img = cv2.imread(IMAGE_PATH)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

resized = cv2.resize(img_rgb, (INPUT_SIZE, INPUT_SIZE))
resized = resized.astype(np.float32) / 255.0
resized = np.expand_dims(resized, axis=0)

# Run inference
interpreter.set_tensor(input_details[0]["index"], resized)
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]["index"])
score = float(np.max(output))
fight = score > CONF_THRESHOLD

# Display result
label = "FIGHT" if fight else "NO FIGHT"
color = "red" if fight else "green"

plt.figure(figsize=(6, 6))
plt.imshow(img_rgb)
plt.title(f"{label} | confidence={score:.3f}", color=color, fontsize=14)
plt.axis("off")
plt.show()

print(f"[RESULT] {label}, confidence={score:.3f}")
