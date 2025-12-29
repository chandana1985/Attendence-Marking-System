import cv2
import numpy as np
import os

# Create LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Load Haar Cascade
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

dataset_path = "dataset"

faces = []
ids = []

print("Training started...")

# Loop through each student folder
for folder_name in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder_name)

    if not os.path.isdir(folder_path):
        continue

    # Extract numeric ID from folder name (e.g., 1_Alice → 1)
    try:
        student_id = int(folder_name.split("_")[0])
    except:
        continue

    # Loop through images inside the folder
    for image_name in os.listdir(folder_path):
        image_path = os.path.join(folder_path, image_name)

        gray_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray_img is None:
            continue

        faces_detected = face_detector.detectMultiScale(gray_img, 1.2, 5)

        for (x, y, w, h) in faces_detected:
            faces.append(gray_img[y:y+h, x:x+w])
            ids.append(student_id)

print(f"Total faces trained: {len(faces)}")

# Train the recognizer
recognizer.train(faces, np.array(ids))

# Save trained model
recognizer.save("trainer.yml")

print("Training completed successfully!")
print("Model saved as trainer.yml")