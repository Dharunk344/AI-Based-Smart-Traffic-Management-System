import cv2
import time
from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")

# Load video
cap = cv2.VideoCapture("traffic.mp4")

# Signal timing function
def get_signal_time(vehicle_count):
    if vehicle_count > 30:
        return 60
    elif vehicle_count > 15:
        return 40
    else:
        return 20

# -------------------------------
# VARIABLES (IMPORTANT)
# -------------------------------
signal_time = 20
start_time = time.time()
timer_started = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO Detection
    results = model(frame)
    vehicle_count = 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])

            # Vehicle classes (car, bike, bus, truck)
            if cls in [2, 3, 5, 7]:
                vehicle_count += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    # -------------------------------
    # TIMER LOGIC (FIXED)
    # -------------------------------
    if not timer_started:
        signal_time = get_signal_time(vehicle_count)
        start_time = time.time()
        timer_started = True

    elapsed = int(time.time() - start_time)
    remaining_time = signal_time - elapsed

    if remaining_time <= 0:
        timer_started = False  # reset for next cycle

    # -------------------------------
    # DISPLAY
    # -------------------------------
    cv2.putText(frame, f"Vehicles: {vehicle_count}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.rectangle(frame, (20, 80), (250, 150), (0,0,0), -1)
    cv2.putText(frame, f"Time: {max(0, remaining_time)}s", (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,255), 3)

    cv2.imshow("Traffic System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()