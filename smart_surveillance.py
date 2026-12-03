
import cv2
import numpy as np
import os
import time
from datetime import datetime
from ultralytics import YOLO

# ==========================================
# SMART SURVEILLANCE USING AI
# Domain: Artificial Intelligence with Python
# ==========================================

# Load pretrained YOLO AI model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Create folder for security evidence
os.makedirs("security_alerts", exist_ok=True)

# Detection settings
CONFIDENCE = 0.45
ALERT_DELAY = 5
last_alert = 0

# Define restricted area
restricted_area = np.array([
    [150, 100],
    [550, 100],
    [550, 400],
    [150, 400]
], dtype=np.int32)

print("SMART SURVEILLANCE SYSTEM STARTED")
print("Press Q to stop surveillance")

# ==========================================
# SECURITY ALERT FUNCTION
# ==========================================

def security_alert(frame):

    global last_alert

    current_time = time.time()

    if current_time - last_alert >= ALERT_DELAY:

        timestamp = datetime.now().strftime(
            "%Y-%m-%d_%H-%M-%S"
        )

        filename = (
            f"security_alerts/alert_{timestamp}.jpg"
        )

        cv2.imwrite(filename, frame)

        print("\n!!! SECURITY ALERT !!!")
        print("Unauthorized area entry detected")
        print("Evidence saved:", filename)

        last_alert = current_time


# ==========================================
# MAIN SURVEILLANCE LOOP
# ==========================================

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        print("Camera connection failed")
        break

    # AI object detection
    results = model.predict(
        frame,
        conf=CONFIDENCE,
        verbose=False
    )

    intrusion = False

    # Draw restricted area
    cv2.polylines(
        frame,
        [restricted_area],
        True,
        (0, 0, 255),
        2
    )

    # Process detected objects
    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(
                int, box.xyxy[0]
            )

            object_name = model.names[class_id]

            # Person detection
            if object_name == "person":

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                # Check restricted area
                inside = cv2.pointPolygonTest(
                    restricted_area,
                    (center_x, center_y),
                    False
                )

                if inside >= 0:

                    intrusion = True
                    color = (0, 0, 255)

                    cv2.putText(
                        frame,
                        "INTRUSION DETECTED",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

                else:
                    color = (0, 255, 0)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Person {confidence:.2f}",
                    (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            else:

                # Display other detected objects
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    object_name,
                    (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    2
                )

    # ======================================
    # DISPLAY SECURITY STATUS
    # ======================================

    if intrusion:

        cv2.putText(
            frame,
            "WARNING: SECURITY ALERT",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        security_alert(frame)

    else:

        cv2.putText(
            frame,
            "STATUS: SYSTEM NORMAL",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Display surveillance footage
    cv2.imshow(
        "SMART SURVEILLANCE USING AI",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ==========================================
# CLOSE SYSTEM
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("Surveillance system stopped.")
