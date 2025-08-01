import gradio as gr
import cv2
import tempfile
import os
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8s.pt")

def detect_objects(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "Error opening video."

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Temporary output file
    temp_output = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    out = cv2.VideoWriter(temp_output.name, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    frame_count = 0
    detections_log = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]
        for box in results.boxes:
            cls = model.names[int(box.cls[0])]
            if cls in ["person", "car", "motorbike", "bicycle", "bus", "truck"]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                color = (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{cls} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                detections_log.append(f"Frame {frame_count}: {label}")

        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()

    # Return processed video and log
    return temp_output.name, "\n".join(detections_log[:200])  # limit logs to avoid overload

# Gradio Interface
iface = gr.Interface(
    fn=detect_objects,
    inputs=gr.Video(label="Upload Traffic Video"),  # <-- fixed here
    outputs=[
        gr.Video(label="Processed Video"),
        gr.Textbox(label="Detections Log", lines=15, interactive=False)
    ],
    title="Traffic Detection using YOLOv8",
    description="Upload a traffic video to detect vehicles and people using YOLOv8. Powered by Ultralytics and Gradio."
)

if __name__ == "__main__":
    iface.launch()
