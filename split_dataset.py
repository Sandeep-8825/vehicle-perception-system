import os
import shutil
import random

source_dir = "data/classification/raw"
train_dir = "data/classification/train"
val_dir = "data/classification/val"

split_ratio = 0.8

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

for class_name in os.listdir(source_dir):
    class_path = os.path.join(source_dir, class_name)

    if not os.path.isdir(class_path):
        continue

    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    random.shuffle(images)

    split_index = int(len(images) * split_ratio)

    train_images = images[:split_index]
    val_images = images[split_index:]

    class_train_path = os.path.join(train_dir, class_name.lower().replace(" ", "_"))
    class_val_path = os.path.join(val_dir, class_name.lower().replace(" ", "_"))

    os.makedirs(class_train_path, exist_ok=True)
    os.makedirs(class_val_path, exist_ok=True)

    for img in train_images:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(class_train_path, img))

    for img in val_images:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(class_val_path, img))

print("Dataset split completed successfully!")
