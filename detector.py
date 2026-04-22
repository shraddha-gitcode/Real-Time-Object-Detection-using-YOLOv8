import cv2
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self):
        # Load YOLOv8 small model
        self.model = YOLO("yolov8s.pt")

    def detect(self, frame):
        # Perform tracking
        results = self.model.track(frame, persist=True)

        for r in results:
            boxes = r.boxes

            if boxes is None:
                continue

            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                # tracking ID
                track_id = int(box.id[0]) if box.id is not None else -1

                label = self.model.names[cls]

                text = f"ID:{track_id} {label} {conf:.2f}"

                # Draw rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

                # Put label
                cv2.putText(frame, text, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        return frame