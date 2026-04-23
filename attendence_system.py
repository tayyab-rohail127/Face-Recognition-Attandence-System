import os
import cv2
import numpy as np
import csv
from datetime import datetime
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# DEVICE
# =========================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =========================
# MODELS
# =========================
mtcnn = MTCNN(keep_all=False, device=device)  # Only best face
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# =========================
# BUILD DATABASE
# =========================
def build_database(dataset_path="dataset"):
    database = {}

    print("[INFO] Building face database...")

    for person_name in os.listdir(dataset_path):
        person_path = os.path.join(dataset_path, person_name)

        if not os.path.isdir(person_path):
            continue

        embeddings = []

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)

            img = cv2.imread(img_path)
            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Detect & align face
            face = mtcnn(img_rgb)

            if face is None:
                continue

            face = face.to(device)  # shape: [3,160,160]

            with torch.no_grad():
                emb = resnet(face.unsqueeze(0)).cpu().numpy()[0]  # add batch here only

            embeddings.append(emb)

        if len(embeddings) > 0:
            database[person_name] = embeddings
            print(f"[INFO] {person_name}: {len(embeddings)} images loaded")

    print("[INFO] Database ready!\n")
    return database

# =========================
# RECOGNITION
# =========================
def recognize(face_embedding, database, threshold=0.6):
    best_match = "Unknown"
    best_score = -1

    for name, embeddings in database.items():
        for db_emb in embeddings:
            score = cosine_similarity([face_embedding], [db_emb])[0][0]

            if score > best_score:
                best_score = score
                best_match = name

    if best_score > threshold:
        return best_match, best_score
    else:
        return "Unknown", best_score

# =========================
# ATTENDANCE
# =========================
last_seen = {}

def mark_attendance(name, cooldown=30):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    main_file = f"attendance_{date_str}.csv"
    duplicate_file = f"duplicate_attendance_{date_str}.csv"

    headers = ["Name", "Date", "Time", "Status"]

    # Cooldown logic
    if name in last_seen:
        diff = (now - last_seen[name]).total_seconds()
        if diff < cooldown:
            return

    last_seen[name] = now

    # =========================
    # CREATE FILE WITH HEADERS IF NOT EXISTS
    # =========================
    def ensure_file(file_path):
        if not os.path.exists(file_path):
            with open(file_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)

    ensure_file(main_file)
    ensure_file(duplicate_file)

    # =========================
    # CHECK IF ALREADY MARKED
    # =========================
    already_marked = False

    with open(main_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Name"] == name:
                already_marked = True
                break

    # =========================
    # WRITE DATA
    # =========================
    if not already_marked:
        with open(main_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, date_str, time_str, "Present"])
        print(f"[PRESENT] {name} at {time_str}")

    else:
        with open(duplicate_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, date_str, time_str, "Duplicate"])
        print(f"[DUPLICATE] {name} at {time_str}")

# =========================
# MAIN SYSTEM
# =========================
def run_system():
    database = build_database()

    cap = cv2.VideoCapture(0)

    print("[INFO] Webcam started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        boxes, _ = mtcnn.detect(rgb)

        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)

                face = rgb[y1:y2, x1:x2]

                try:
                    face = cv2.resize(face, (160, 160))
                except:
                    continue

                face_tensor = torch.tensor(face).permute(2, 0, 1).float()
                face_tensor = (face_tensor / 255.0).unsqueeze(0).to(device)

                with torch.no_grad():
                    emb = resnet(face_tensor).cpu().numpy()[0]

                name, score = recognize(emb, database)

                if name != "Unknown":
                    mark_attendance(name)

                # Draw UI
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                label = f"{name} ({score:.2f})"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Face Attendance System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# =========================
# RUN
# =========================
if __name__ == "__main__":
    run_system()