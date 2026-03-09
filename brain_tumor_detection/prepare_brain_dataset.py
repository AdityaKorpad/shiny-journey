import os
import shutil
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR = os.path.join(BASE_DIR, "raw_dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "processed_dataset")

TRAIN_SPLIT = 0.8
CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]

random.seed(42)

def prepare():
    for split in ["train", "val"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

    for cls in CLASSES:
        class_dir = os.path.join(RAW_DIR, cls)

        if not os.path.exists(class_dir):
            raise FileNotFoundError(f"❌ Missing folder: {class_dir}")

        images = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        random.shuffle(images)

        split_idx = int(len(images) * TRAIN_SPLIT)
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]

        for img in train_imgs:
            shutil.copy(
                os.path.join(class_dir, img),
                os.path.join(OUTPUT_DIR, "train", cls, img)
            )

        for img in val_imgs:
            shutil.copy(
                os.path.join(class_dir, img),
                os.path.join(OUTPUT_DIR, "val", cls, img)
            )

        print(f"✅ {cls}: {len(train_imgs)} train | {len(val_imgs)} val")

    print("\n🎉 Dataset prepared successfully")

if __name__ == "__main__":
    prepare()
