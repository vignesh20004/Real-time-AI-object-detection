from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data="merged_dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        workers=2,
        device="cpu",   # ✅ FIXED HERE
        project="runs/detect",
        name="daily_objects"
    )

if __name__ == "__main__":
    main()