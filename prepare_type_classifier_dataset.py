import cv2
import os
from pathlib import Path
from sklearn.model_selection import train_test_split

RAW_DIR = "raw_datasets"
OUT_DIR = "image_type_dataset"
IMG_SIZE = 224

classes = ["brain", "breast"]
image_exts = [".png", ".jpg", ".jpeg"]

# Create output dirs
for split in ["train", "val"]:
    for c in classes:
        os.makedirs(os.path.join(OUT_DIR, split, c), exist_ok=True)

for cls in classes:
    cls_dir = Path(RAW_DIR, cls)

    if not cls_dir.exists():
        raise RuntimeError(f"❌ Folder not found: {cls_dir}")

    # 🔥 RECURSIVE image search
    images = [
        p for p in cls_dir.rglob("*")
        if p.suffix.lower() in image_exts
    ]

    print(f"📂 {cls}: found {len(images)} images")

    if len(images) == 0:
        raise RuntimeError(
            f"❌ No images found in {cls_dir}. "
            "Check folder structure."
        )

    train_imgs, val_imgs = train_test_split(
        images, test_size=0.2, random_state=42
    )

    for split, imgs in [("train", train_imgs), ("val", val_imgs)]:
        for img_path in imgs:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

            out_path = os.path.join(
                OUT_DIR, split, cls, img_path.name
            )
            cv2.imwrite(out_path, img)

print("✅ Router dataset prepared successfully")
