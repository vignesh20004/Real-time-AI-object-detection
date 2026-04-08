from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "merged_dataset"

def count_files(folder, exts=None):
    if not folder.exists():
        return 0
    if exts is None:
        return sum(1 for x in folder.iterdir() if x.is_file())
    return sum(1 for x in folder.iterdir() if x.is_file() and x.suffix.lower() in exts)

def check_split(split):
    img_dir = DATASET_DIR / "images" / split
    lbl_dir = DATASET_DIR / "labels" / split

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    img_files = [x for x in img_dir.iterdir() if x.is_file() and x.suffix.lower() in image_exts]
    lbl_files = [x for x in lbl_dir.iterdir() if x.is_file() and x.suffix.lower() == ".txt"]

    print(f"\nChecking split: {split}")
    print(f"Images: {len(img_files)}")
    print(f"Labels: {len(lbl_files)}")

    missing_labels = []
    empty_labels = []
    missing_images = []

    img_stems = {x.stem for x in img_files}
    lbl_stems = {x.stem for x in lbl_files}

    for img in img_files:
        label_path = lbl_dir / f"{img.stem}.txt"
        if not label_path.exists():
            missing_labels.append(img.name)

    for lbl in lbl_files:
        image_found = any((img_dir / f"{lbl.stem}{ext}").exists() for ext in image_exts)
        if not image_found:
            missing_images.append(lbl.name)

        if lbl.stat().st_size == 0:
            empty_labels.append(lbl.name)

    print(f"Missing labels for images: {len(missing_labels)}")
    print(f"Labels without images: {len(missing_images)}")
    print(f"Empty label files: {len(empty_labels)}")

    if missing_labels[:5]:
        print("Example missing labels:", missing_labels[:5])
    if missing_images[:5]:
        print("Example labels without images:", missing_images[:5])
    if empty_labels[:5]:
        print("Example empty labels:", empty_labels[:5])


def main():
    print(f"Checking dataset at: {DATASET_DIR}")
    check_split("train")
    check_split("val")
    print("\nDataset check finished.")


if __name__ == "__main__":
    main()