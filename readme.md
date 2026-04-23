# 🎯 Face Recognition Attendance System

A real-time **face recognition-based attendance system** built using **FaceNet (facenet-pytorch)** and **OpenCV**.
The system detects faces via webcam, recognizes individuals, and logs attendance in structured CSV files with duplicate handling.

---

## 🚀 Features

* ✅ Real-time face detection using webcam
* ✅ Face recognition using FaceNet embeddings
* ✅ Cosine similarity-based matching
* ✅ Automatic attendance logging
* ✅ Duplicate detection with separate logging
* ✅ Cooldown mechanism to prevent repeated entries
* ✅ Clean CSV format with headers

---

## 🧠 How It Works

1. **Dataset Preparation**

   * Each person has a folder with their images
   * Example:

     ```
     dataset/
      ├── Ali/
      ├── Ahmed/
      ├── Usman/
     ```

2. **Face Detection**

   * Uses MTCNN to detect and align faces

3. **Feature Extraction**

   * FaceNet (InceptionResnetV1) converts faces into embeddings

4. **Recognition**

   * Compares embeddings using cosine similarity

5. **Attendance Logging**

   * First detection → marked as **Present**
   * Repeated detection → marked as **Duplicate**

---

## 📁 Project Structure

```
project_root/
│
├── face_recognition.py
├── dataset/
│   ├── Person1/
            ├──img1.jpg
            ├──img2.jpg
            ├──...
│   ├── Person2/
            ├──img1.jpg
            ├──img2.jpg
            ├──...
│
├── attendance_YYYY-MM-DD.csv
├── duplicate_attendance_YYYY-MM-DD.csv
```

---

## ⚙️ Installation

Create virtual environment (optional but recommended):

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

Install dependencies:

```bash
pip install facenet-pytorch opencv-python scikit-learn numpy
```

---

## ▶️ Usage

Run the system:

```bash
python face_recognition.py
```

* Webcam will open
* Press **`q`** to quit

---

## 📊 Output (CSV Format)

### Attendance File

```
Name,Date,Time,Status
Ali,2026-04-22,10:30:12,Present
```

### Duplicate File

```
Name,Date,Time,Status
Ali,2026-04-22,10:35:10,Duplicate
```

---

## ⚠️ Important Notes

* Ensure **one person per image** in dataset
* Use **10–20 images per person** for better accuracy
* Include variations:

  * Lighting
  * Angles
  * Expressions

---

## 🔧 Configuration

### Adjust Recognition Sensitivity

```python
threshold = 0.6
```

* Increase → stricter matching
* Decrease → more flexible matching

---

## 🚀 Future Improvements

* 🔹 Face alignment optimization
* 🔹 Anti-spoofing (prevent fake faces)
* 🔹 Database integration (PostgreSQL / MongoDB)
* 🔹 Django/Flask API backend
* 🔹 UI dashboard for attendance tracking
* 🔹 Multi-camera support

---

## 💡 Use Cases

* Employee attendance systems
* Classroom monitoring
* Secure access control
* Smart office automation

---

## 🧑‍💻 Author

**Anwaar Muhammad**

---

## ⭐ Contributing

Feel free to fork this repository and improve it. Pull requests are welcome!
