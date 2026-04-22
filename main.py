import cv2
import time
import os
from detector import ObjectDetector

def main():
    detector = ObjectDetector()

    # create output folder
    os.makedirs("outputs", exist_ok=True)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot access webcam")
        return

    print("Press Q to exit")

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # detect objects
        frame = detector.detect(frame)

        # save frames periodically
        frame_count += 1
        if frame_count % 30 == 0:
            filename = f"outputs/frame_{int(time.time())}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Saved: {filename}")

        # display
        cv2.imshow("YOLO Object Detection", frame)

        # exit condition
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()