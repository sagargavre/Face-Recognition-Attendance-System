# AI-Based Face Recognition Student Attendance Management System

A complete, production-ready desktop **Student Attendance Management System** powered by **OpenCV**, **DeepFace (FaceNet512)**, **CustomTkinter**, **SQLite**, **Pandas**, and **OpenPyXL**. Designed and tested for Windows laptops (including the **ASUS TUF Gaming A15**) using the built-in webcam.

---

## Features

- **Administrator Login & Logout** — Salted PBKDF2-HMAC-SHA256 password hashing, session management, and password change in Settings.
- **Student Registration** — Capture **3–5 webcam photos**, automatic single-face/blur/lighting validation, duplicate prevention (Student ID, Roll Number, Email), FaceNet512 512-D embedding extraction, and atomic SQLite storage.
- **Real-Time Face Recognition** — Live webcam feed with green bounding boxes (recognized student name, ID, and similarity %), red boxes for unknown faces, amber scanning indicator, configurable threshold, and cooldown deduplication.
- **Automatic Attendance Marking** — Marks attendance with exact date & time automatically on recognition, enforcing **one entry per student per day** at both code and SQLite constraint level.
- **Modern CustomTkinter Dashboard** — Sidebar navigation, 4 live KPI cards (Total Students, Present Today, Absent Today, Total Records), recent check-ins table, and Light/Dark theme switcher.
- **Student Management** — View all students, search by name/ID/roll/email, filter by department/class, inspect full profile & stored face thumbnails, edit details, re-capture face images, and delete students (cascading DB + image cleanup).
- **Attendance Records** — Search & filter by name, exact date, month (`YYYY-MM`), or class; Daily / Monthly / All views; manual check-in; delete mistaken entries.
- **Reports & Export** — Daily, Weekly, Monthly, and Individual Student reports with attendance percentage calculation and export to **CSV** and professionally formatted **Excel (`.xlsx`)**.

> **Security Note (Liveness Detection):** Standard 2D face recognition using OpenCV + FaceNet512 does **not** include anti-spoofing / liveness detection (e.g., rejecting a printed photo or phone screen). Use supervised check-ins; blink/depth-based liveness detection can be added later as an optional module.

---

## Project Structure

```text
Face_Recognition_Attendance/
│
├── main.py                      # Application entry point
├── config.py                    # Paths, defaults, JSON settings persistence
├── requirements.txt             # Python dependencies
├── README.md                    # Complete setup & troubleshooting guide
│
├── database/
│   ├── db_connection.py         # Thread-safe SQLite connection & transactions
│   └── database_setup.py        # Schema creation & initial admin seeding
│
├── modules/
│   ├── security.py              # PBKDF2 hashing & input validation
│   ├── auth.py                  # Admin login/logout/password change
│   ├── camera.py                # Safe Windows webcam wrapper (DSHOW/MSMF fallback)
│   ├── face_engine.py           # OpenCV detection + DeepFace FaceNet512 embeddings
│   ├── student_registration.py  # Registration workflow + atomic rollback
│   ├── face_recognition.py      # Real-time frame processor + cooldowns + overlays
│   ├── attendance.py            # Auto-marking, stats, filtered queries
│   ├── student_management.py    # CRUD, photo updates, cascade delete
│   └── reports.py               # Daily/weekly/monthly/individual reports + CSV/Excel
│
├── gui/
│   ├── styles.py                # Color palette (light/dark), fonts, Treeview theme
│   ├── widgets.py               # StatCard, PageHeader, DataTable, StatusBanner
│   ├── login_page.py            # Admin login screen
│   ├── dashboard.py             # Sidebar shell & KPI home dashboard
│   ├── registration_page.py     # Student form + webcam capture
│   ├── recognition_page.py      # Live recognition & activity log
│   ├── students_page.py         # Manage students + modals
│   ├── attendance_page.py       # Attendance log & filters
│   ├── reports_page.py          # Reports preview & CSV/Excel export
│   └── settings_page.py         # Threshold, camera, theme, password
│
├── tests/
│   └── test_system.py           # Automated unit & integration tests
│
├── data/
│   ├── students/                # Saved student face images
│   ├── embeddings/              # Average embedding backups (.npy)
│   └── attendance.db            # SQLite database (auto-created)
│
└── exports/                     # Exported CSV and Excel reports
```

---

## Default Administrator Login

- **Username:** `admin`
- **Password:** `admin123`

> Change this password after your first login under **Settings → Administrator Security**.

---

## Step-by-Step Setup (Windows PowerShell)

### 1. Check Python Installation
Python **3.10 – 3.12 (64-bit)** is recommended.

```powershell
python --version
```

If Python is not installed, download Python 3.12 from https://www.python.org/downloads/ and **check "Add python.exe to PATH"** during installation.

### 2. Navigate to the Project Folder

```powershell
cd C:\Users\Asus\.gemini\antigravity\scratch\Face_Recognition_Attendance
```

### 3. Create & Activate a Virtual Environment (Recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run once:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 4. Upgrade pip & Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on Python 3.12 + DeepFace:** `tf-keras` is included in `requirements.txt` and `config.py` sets `TF_USE_LEGACY_KERAS=1` automatically so DeepFace FaceNet512 runs smoothly with TensorFlow 2.16+/2.21+.

### 5. Verify Built-in Webcam Permission (ASUS TUF Gaming A15)

1. Open **Windows Settings → Privacy & security → Camera**.
2. Turn ON **Camera access** and **Let desktop apps access your camera**.
3. Ensure no other app (Zoom, Teams, Camera app, browser) is currently using the webcam.
4. Quick webcam test in PowerShell:
```powershell
python -c "import cv2; c=cv2.VideoCapture(0, cv2.CAP_DSHOW); ok,f=c.read(); print('Webcam OK:', ok, f.shape if ok else None); c.release()"
```

### 6. Initialize the Database

```powershell
python database\database_setup.py
```
*(The app also initializes the database automatically on startup.)*

### 7. Run the Application

```powershell
python main.py
```

---

## How to Run in VS Code

1. Open **VS Code**.
2. Click **File → Open Folder...** and select:
   `C:\Users\Asus\.gemini\antigravity\scratch\Face_Recognition_Attendance`
3. Install the official **Python** extension (by Microsoft) if not already installed.
4. Press `Ctrl + Shift + P`, type **`Python: Select Interpreter`**, and select your Python 3.12 interpreter (or `.venv\Scripts\python.exe` if you created a venv).
5. Open **`main.py`** and click the **▶ Run Python File** button in the top-right corner (or press `F5` / run `python main.py` in the VS Code terminal).

---

## Usage Guide

1. **Login** with `admin` / `admin123`.
2. **Register Student:**
   - Open **Register Student** from the sidebar.
   - Fill in Student ID, Full Name, Roll Number, Department, Class/Year, and Email.
   - Click **Start Camera**, look straight at the webcam in good light, and click **Capture Photo** **3 to 5 times** (slight head angle variations improve accuracy).
   - Click **Register Student**. The system validates each photo, generates FaceNet512 embeddings (first run downloads the FaceNet512 weights ~90 MB once), and saves everything to SQLite.
3. **Start Real-Time Face Recognition:**
   - Open **Face Recognition** and click **▶ Start Recognition**.
   - Registered students appear with a **green bounding box**, name, ID, and match %.
   - Unknown faces appear with a **red bounding box** labeled `Unknown Person`.
   - Attendance is automatically recorded **once per day** per student.
4. **Manage Students:** Search, filter, view profile + stored photos, edit details, re-capture face images, or delete a student (removes DB row, embeddings, attendance, and photos).
5. **View Attendance Records:** Toggle **Daily**, **Monthly**, or **All Records**, search by name, filter by date or class, or add a manual check-in.
6. **Generate & Export Reports:** Open **Reports**, pick **Daily / Weekly / Monthly / Individual Student**, click **Generate Report**, and export to **CSV** or **Excel (`.xlsx`)**. Files are saved in the `exports/` folder.

---

## Running Automated Tests

```powershell
pytest -v
```

---

## Common Errors & Solutions

| Error / Issue | Cause | Solution |
|---|---|---|
| `Unable to access webcam (index 0)` | Camera blocked by privacy settings or used by another app | Close Zoom/Teams/Camera app, enable Windows Camera Privacy for desktop apps, or try index `1` in **Settings → Detect Cameras**. |
| `No face detected` / blurry warning | Poor lighting or sitting too far | Move closer to webcam, face a light source (avoid backlight), hold still when capturing. |
| `ModuleNotFoundError: No module named 'tf_keras'` | Keras 3 compatibility missing on Python 3.12 | Run `pip install tf-keras` and restart the app. |
| First recognition takes 10–30 seconds | FaceNet512 weights downloading on first use | Wait once with internet connected; weights are cached in `C:\Users\<You>\.deepface\weights\`. |
| False "Unknown Person" for a registered student | Lighting changed or threshold too strict | Increase **Matching Threshold** slightly in **Settings** (e.g., `0.38`–`0.42`) or re-capture 5 varied photos in **Manage Students → Update Face Images**. |
| Wrong person matched | Threshold too loose | Lower **Matching Threshold** in **Settings** (e.g., `0.28`–`0.32`). |
| `DatabaseError` / locked DB | Multiple instances open at once | Close duplicate windows of `main.py` and retry. |
| Slow FPS during recognition | CPU running deep neural net too often | Increase **Inference Interval (ms)** in **Settings** (e.g., `1200`–`1500`). |
