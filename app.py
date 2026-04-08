import time
import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="AI Object Detector", layout="wide")

MODEL_PATH = "models/best.pt"

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

st.title("Real-Time Everyday Object Detector")

confidence = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.4, 0.05)
camera_index = st.sidebar.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)

run = st.sidebar.checkbox("Start Webcam")
stop_button = st.sidebar.button("Stop")

frame_placeholder = st.empty()
info_placeholder = st.empty()

if "run_state" not in st.session_state:
    st.session_state.run_state = False

if run:
    st.session_state.run_state = True

if stop_button:
    st.session_state.run_state = False

cap = None

if st.session_state.run_state:
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        st.error("Could not open webcam.")
        st.session_state.run_state = False
    else:
        prev_time = 0

        while st.session_state.run_state:
            ret, frame = cap.read()
            if not ret:
                st.error("Could not read frame from webcam.")
                break

            results = model(frame, conf=confidence, verbose=False)
            annotated_frame = results[0].plot()

            current_time = time.time()
            fps = 0 if prev_time == 0 else 1 / (current_time - prev_time)
            prev_time = current_time

            detected_names = []
            boxes = results[0].boxes

            if boxes is not None and boxes.cls is not None:
                class_ids = boxes.cls.cpu().numpy().astype(int)
                for class_id in class_ids:
                    detected_names.append(model.names[class_id])

            unique_names = sorted(list(set(detected_names)))
            detected_text = ", ".join(unique_names) if unique_names else "None"

            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(annotated_frame, channels="RGB", use_container_width=True)

            info_placeholder.markdown(
                f"""
                **FPS:** {fps:.2f}  
                **Detected Objects:** {detected_text}
                """
            )

        if cap is not None:
            cap.release()