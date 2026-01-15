import cv2
from ultralytics import YOLO

model = YOLO("models/yolov8n.pt")

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    max_people = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.5)
        count = 0

        for r in results:
            for c in r.boxes.cls:
                if int(c) == 0:  # person class
                    count += 1

        max_people = max(max_people, count)

    cap.release()

    if max_people > 30:
        level = "HIGH"
    elif max_people > 10:
        level = "MEDIUM"
    else:
        level = "LOW"

    return max_people, level
