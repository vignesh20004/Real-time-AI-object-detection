import os
import shutil
from pathlib import Path
import yaml

# =========================================================
# CONFIG
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

COCO_DIR = BASE_DIR / "data_sources" / "coco_raw"
ROBOFLOW_DIR = BASE_DIR / "data_sources" / "roboflow_raw"
MERGED_DIR = BASE_DIR / "merged_dataset"

# Final class list for your project
FINAL_CLASSES = [
    "pen",
    "cell phone",
    "laptop",
    "keyboard",
    "mouse",
    "bottle",
    "cup",
    "backpack",
    "remote",
    "scissors",
]

# COCO original class id -> final class id
# Only keep classes you actually want
COCO_CLASS_MAP = {
    67: 1,  # cell phone
    63: 2,  # laptop
    66: 3,  # keyboard
    64: 4,  # mouse
    39: 5,  # bottle
    41: 6,  # cup
    24: 7,  # backpack
    65: 8,  # remote
    76: 9,  # scissors
}

# Roboflow class name -> final class id
# Edit this to match your Roboflow dataset class names exactly
ROBOFLOW_NAME_TO_FINAL_ID = {
    "pen": 0
}

# =========================================================
# HELPERS
# =========================================================

def make_dirs():
    """Create final merged dataset folders."""
    for subdir in [
        MERGED_DIR / "images" / "train",
        MERGED_DIR / "images" / "val",
        MERGED_DIR / "labels" / "train",
        MERGED_DIR / "labels" / "val",
    ]:
        subdir.mkdir(parents=True, exist_ok=True)


def load_roboflow_yaml():
    """Load Roboflow data.yaml to get class names."""
    yaml_path = ROBOFLOW_DIR / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Roboflow data.yaml not found: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    names = data.get("names", [])
    if isinstance(names, dict):
        # Convert dict like {0:'pen',1:'phone'} to ordered list
        names = [names[k] for k in sorted(names.keys())]
    return names


def safe_copy(src: Path, dst: Path):
    """Copy file, but avoid overwriting by renaming if needed."""
    if not dst.exists():
        shutil.copy2(src, dst)
        return dst

    stem = dst.stem
    suffix = dst.suffix
    parent = dst.parent

    counter = 1
    while True:
        new_dst = parent / f"{stem}_{counter}{suffix}"
        if not new_dst.exists():
            shutil.copy2(src, new_dst)
            return new_dst
        counter += 1


def remap_label_file(src_label_path: Path, dst_label_path: Path, class_map: dict):
    """
    Read YOLO label file, remap class ids, and write only desired classes.
    class_map = {old_id: new_id}
    """
    if not src_label_path.exists():
        return False

    kept_lines = []

    with open(src_label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        old_class_id = int(parts[0])

        if old_class_id not in class_map:
            continue

        new_class_id = class_map[old_class_id]
        parts[0] = str(new_class_id)
        kept_lines.append(" ".join(parts))

    if not kept_lines:
        return False

    with open(dst_label_path, "w", encoding="utf-8") as f:
        f.write("\n".join(kept_lines) + "\n")

    return True


def build_roboflow_id_map(roboflow_names):
    """Convert Roboflow original ids to final ids using class names."""
    id_map = {}
    for old_id, class_name in enumerate(roboflow_names):
        if class_name in ROBOFLOW_NAME_TO_FINAL_ID:
            id_map[old_id] = ROBOFLOW_NAME_TO_FINAL_ID[class_name]
    return id_map


def process_split(
    src_images_dir: Path,
    src_labels_dir: Path,
    dst_images_dir: Path,
    dst_labels_dir: Path,
    class_map: dict,
    prefix: str
):
    """
    Copy images + remap labels.
    Only copies image if the remapped label file has at least one valid object.
    """
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    total = 0
    kept = 0

    for img_path in src_images_dir.iterdir():
        if not img_path.is_file() or img_path.suffix.lower() not in image_extensions:
            continue

        total += 1
        label_path = src_labels_dir / f"{img_path.stem}.txt"

        new_img_name = f"{prefix}_{img_path.name}"
        new_label_name = f"{prefix}_{img_path.stem}.txt"

        dst_img_path = dst_images_dir / new_img_name
        dst_label_path = dst_labels_dir / new_label_name

        has_valid_objects = remap_label_file(label_path, dst_label_path, class_map)

        if has_valid_objects:
            shutil.copy2(img_path, dst_img_path)
            kept += 1
        else:
            if dst_label_path.exists():
                dst_label_path.unlink()

    print(f"[{prefix}] Total images checked: {total}, kept: {kept}")


def write_final_yaml():
    data = {
        "path": str(MERGED_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(FINAL_CLASSES)}
    }

    yaml_path = MERGED_DIR / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, sort_keys=False, allow_unicode=True)

    print(f"Final data.yaml written to: {yaml_path}")


# =========================================================
# MAIN
# =========================================================

def main():
    make_dirs()

    # -------------------------
    # Process COCO
    # -------------------------
    print("\nProcessing COCO dataset...")
    process_split(
        src_images_dir=COCO_DIR / "images" / "train",
        src_labels_dir=COCO_DIR / "labels" / "train",
        dst_images_dir=MERGED_DIR / "images" / "train",
        dst_labels_dir=MERGED_DIR / "labels" / "train",
        class_map=COCO_CLASS_MAP,
        prefix="coco"
    )

    process_split(
        src_images_dir=COCO_DIR / "images" / "val",
        src_labels_dir=COCO_DIR / "labels" / "val",
        dst_images_dir=MERGED_DIR / "images" / "val",
        dst_labels_dir=MERGED_DIR / "labels" / "val",
        class_map=COCO_CLASS_MAP,
        prefix="coco"
    )

    # -------------------------
    # Process Roboflow
    # -------------------------
    print("\nProcessing Roboflow dataset...")
    roboflow_names = load_roboflow_yaml()
    roboflow_class_map = build_roboflow_id_map(roboflow_names)

    print("Roboflow names:", roboflow_names)
    print("Roboflow remap:", roboflow_class_map)

    process_split(
        src_images_dir=ROBOFLOW_DIR / "train" / "images",
        src_labels_dir=ROBOFLOW_DIR / "train" / "labels",
        dst_images_dir=MERGED_DIR / "images" / "train",
        dst_labels_dir=MERGED_DIR / "labels" / "train",
        class_map=roboflow_class_map,
        prefix="rf"
    )

    process_split(
        src_images_dir=ROBOFLOW_DIR / "valid" / "images",
        src_labels_dir=ROBOFLOW_DIR / "valid" / "labels",
        dst_images_dir=MERGED_DIR / "images" / "val",
        dst_labels_dir=MERGED_DIR / "labels" / "val",
        class_map=roboflow_class_map,
        prefix="rf"
    )

    write_final_yaml()
    print("\nMerge + remap completed successfully.")


if __name__ == "__main__":
    main()