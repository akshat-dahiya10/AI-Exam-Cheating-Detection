# AI-Based Exam Cheating Detection System

An AI-powered online exam proctoring system that uses Computer Vision and Deep Learning to monitor students during examinations and identify potentially suspicious activities in real time.

## Project Overview

The AI-Based Exam Cheating Detection System is designed to assist online examination monitoring by detecting suspicious student activities through video analysis.

The system uses multiple computer vision techniques to analyze facial presence, head movements, eye movements, and mobile phone usage. It also provides a dashboard for monitoring activities, analyzing suspicious events, and generating examination reports.

## Key Features

- **Face Detection:** Detects the presence of students during examinations.
- **Head Pose Detection:** Identifies unusual head movements and viewing directions.
- **Eye Tracking:** Monitors eye movement and gaze direction.
- **Mobile Phone Detection:** Uses YOLOv8 to identify mobile phones in video frames.
- **Suspicious Activity Analysis:** Analyzes detected activities and calculates risk levels.
- **Advanced Dashboard:** Displays examination statistics, risk analytics, and student activity insights.
- **Activity Logs:** Maintains records of detected suspicious activities.
- **Exam Reports:** Generates examination summaries and reports.
- **Video-Based Monitoring:** Supports examination video uploads for analysis.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web dashboard |
| OpenCV | Video processing |
| MediaPipe | Face landmarks and eye tracking |
| YOLOv8 | Mobile phone detection |
| NumPy | Numerical computations |
| Pandas | Data handling |
| Streamlit-WebRTC | Real-time video streaming |

## Project Structure

```text
AI-Exam-Cheating-Detection/
│
├── detection/
│   ├── face_detection.py
│   ├── head_pose.py
│   ├── eye_tracking.py
│   ├── phone_detection.py
│   └── suspicious_activity.py
│
├── app.py
├── requirements.txt
├── yolov8n.pt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Navigate to the Project Directory

```bash
cd AI-Exam-Cheating-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```powershell
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## How It Works

1. The user enters examination and student details.
2. An examination video is uploaded for analysis.
3. The system processes video frames using computer vision models.
4. Face detection checks student presence.
5. Head pose and eye tracking analyze student movements.
6. YOLOv8 detects mobile phones.
7. The suspicious activity analyzer evaluates detected events.
8. The dashboard displays activity statistics and risk levels.
9. Examination reports and activity logs are generated.

## Risk Analysis

The system analyzes suspicious events and categorizes the overall risk level into:

- **Low Risk**
- **Medium Risk**
- **High Risk**

Risk levels are calculated using the suspicious activity analysis module.

## Testing and Evaluation

The project includes testing and evaluation of:

- Face detection performance.
- Head pose detection.
- Eye tracking accuracy.
- Mobile phone detection.
- Suspicious activity identification.
- Different lighting conditions.
- False positive scenarios.
- Video processing performance.

## Applications

- Online examination monitoring.
- Educational institutions.
- Remote assessment systems.
- AI-assisted examination supervision.

## Future Scope

- Cloud-based deployment.
- Database integration for persistent examination records.
- Improved detection under challenging lighting conditions.
- Integration with online examination platforms.
- Multi-student monitoring capabilities.

## Author

**Akshat Dahiya**

AI-Based Exam Cheating Detection System

## License

This project is developed for educational and academic purposes.