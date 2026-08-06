import cv2
import pickle
import numpy as np
import os

# Read only training dataset
dataset_dir = os.path.join(os.getcwd(), "archive", "train")

# Output folder
data_dir = os.path.join(os.getcwd(), "array")
os.makedirs(data_dir, exist_ok=True)

image_data = []
labels = []

# Class mapping
classes = os.listdir(dataset_dir)
classes.sort()

label_map = {cls: idx for idx, cls in enumerate(classes)}
print("label_map:", label_map)

# Process images
for cls in classes:
    class_path = os.path.join(dataset_dir, cls)

    if not os.path.isdir(class_path):
        continue

    for file in os.listdir(class_path):
        img_path = os.path.join(class_path, file)

        image = cv2.imread(img_path)

        if image is None:
            continue

        image = cv2.resize(image, (48, 48))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = image / 255.0

        image_data.append(image)
        labels.append(label_map[cls])

# Convert to array
image_data = np.array(image_data, dtype="float32")
labels = np.array(labels)

print("Image shape:", image_data.shape)
print("Label shape:", labels.shape)

# Save
with open(os.path.join(data_dir, "train_images.p"), "wb") as f:
    pickle.dump(image_data, f)

with open(os.path.join(data_dir, "train_labels.p"), "wb") as f:
    pickle.dump(labels, f)

print("Training dataset processed and saved.")