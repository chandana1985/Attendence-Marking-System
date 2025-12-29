import cv2
import pandas as pd
from datetime import datetime
import os
from collections import defaultdict

# ---------------- LOAD MODEL ----------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- LOAD ID → NAME ----------------
name_map = {}
dataset_path = "dataset"

for folder in os.listdir(dataset_path):
    if "_" in folder:
        sid, name = folder.split("_", 1)
        name_map[int(sid)] = name

# ---------------- CAMERA ----------------
cam = cv2.VideoCapture(0)

attendance = []
marked = set()

# Confidence threshold (STRICT)
THRESHOLD = 55

# Frame-wise confirmation counter
confirm_count = defaultdict(int)
CONFIRM_FRAMES = 5   # must match 5 frames continuously

print("Attendance started")
print("Only correctly trained people will be marked")
print("Press 'q' or ESC to stop")

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200, 200))

        sid, confidence = recognizer.predict(face_img)

        # -------- VALIDATION LOGIC --------
        if sid in name_map and confidence < THRESHOLD:
            confirm_count[sid] += 1
        else:
            confirm_count[sid] = 0

        # Only accept after N confirmations
        if confirm_count[sid] >= CONFIRM_FRAMES:
            name = name_map[sid]

            if name not in marked:
                now = datetime.now()
                attendance.append([
                    name,
                    now.strftime("%Y-%m-%d"),
                    now.strftime("%H:%M:%S")
                ])
                marked.add(name)

            label = name
            color = (0, 255, 0)

        else:
            label = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Attendance System", frame)

    key = cv2.waitKey(1)
    if key == ord('q') or key == 27:
        break

# ---------------- CLEANUP ----------------
cam.release()
cv2.destroyAllWindows()

# ---------------- SAVE ATTENDANCE ----------------
if attendance:
    df = pd.DataFrame(attendance, columns=["Name", "Date", "Time"])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"attendance_{timestamp}.csv"
    df.to_csv(filename, index=False)

    print(f"Attendance saved as {filename}")
    print("Students marked:", len(marked))
else:
    print("No valid trained person detected")