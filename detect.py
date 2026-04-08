import cv2
import time
from ultralytics import YOLO

MODEL_PATH = "models/best.pt"
CAMERA_INDEX = 0
WINDOW_NAME = "Real-Time Object Detection"

def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        results = model(frame, conf=0.4, verbose=False)
        annotated_frame = results[0].plot()

        current_time = time.time()
        fps = 0 if prev_time == 0 else 1 / (current_time - prev_time)
        prev_time = current_time

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        detected_names = []
        boxes = results[0].boxes

        if boxes is not None and boxes.cls is not None:
            class_ids = boxes.cls.cpu().numpy().astype(int)
            for class_id in class_ids:
                detected_names.append(model.names[class_id])

        unique_names = list(set(detected_names))
        detected_text = "Detected: " + (", ".join(unique_names) if unique_names else "None")

        cv2.putText(
            annotated_frame,
            detected_text,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow(WINDOW_NAME, annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):  # ESC or q
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()