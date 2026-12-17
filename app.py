
import streamlit as st
import cv2
import tempfile
import os
import pandas as pd
import time
from datetime import datetime

from detection.face_detection import FaceDetector
from detection.head_pose import HeadPoseDetector
from detection.eye_tracking import EyeTracker
from detection.phone_detection import PhoneDetector
from detection.suspicious_activity import SuspiciousActivityAnalyzer


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Exam Proctoring System",
    page_icon="🎓",
    layout="wide"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
}

div[data-testid="stMetric"] {
    background-color: rgba(128,128,128,0.08);
    padding: 14px;
    border-radius: 10px;
}

.dashboard-card {
    padding: 15px;
    border-radius: 10px;
    background-color: rgba(128,128,128,0.08);
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. SESSION STATE
# =========================================================

if "activity_logs" not in st.session_state:
    st.session_state.activity_logs = []

if "processing_summary" not in st.session_state:
    st.session_state.processing_summary = None

if "score_history" not in st.session_state:
    st.session_state.score_history = []

if "risk_history" not in st.session_state:
    st.session_state.risk_history = []

# Phase 9: Store every completed exam
if "exam_history" not in st.session_state:
    st.session_state.exam_history = []


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def safe_dataframe(records):
    """Create a safe DataFrame from records."""
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def calculate_risk_distribution(exams):
    """Calculate risk-level distribution."""
    distribution = {
        "Low": 0,
        "Medium": 0,
        "High": 0
    }

    for exam in exams:
        risk = exam.get("Final Risk Level", "Low")

        if risk in distribution:
            distribution[risk] += 1

    return distribution


def get_student_statistics(exams):
    """Generate student-wise statistics."""

    student_records = {}

    for exam in exams:
        student_id = str(
            exam.get("Student ID") or "Not Provided"
        )

        if student_id not in student_records:
            student_records[student_id] = {
                "Student ID": student_id,
                "Student Name": exam.get(
                    "Student Name"
                ) or "Not Provided",
                "Total Exams": 0,
                "Average Suspicion Score": 0,
                "Maximum Suspicion Score": 0,
                "High Risk Exams": 0,
                "Total Phone Detections": 0,
                "Total No Face Frames": 0
            }

        record = student_records[student_id]

        record["Total Exams"] += 1

        record["Average Suspicion Score"] += exam.get(
            "Final Suspicion Score", 0
        )

        record["Maximum Suspicion Score"] = max(
            record["Maximum Suspicion Score"],
            exam.get("Maximum Suspicion Score", 0)
        )

        if exam.get("Final Risk Level") == "High":
            record["High Risk Exams"] += 1

        record["Total Phone Detections"] += exam.get(
            "Total Phone Detections", 0
        )

        record["Total No Face Frames"] += exam.get(
            "No Face Frames", 0
        )

    results = []

    for record in student_records.values():

        total = record["Total Exams"]

        record["Average Suspicion Score"] = round(
            record["Average Suspicion Score"] / total,
            2
        )

        results.append(record)

    return results


# =========================================================
# 5. SIDEBAR
# =========================================================

st.sidebar.title("🎓 AI Proctoring System")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Live Monitoring",
        "Advanced Dashboard",
        "Activity Logs",
        "Exam Reports",
        "Settings"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Exam Information")

student_name = st.sidebar.text_input(
    "Student Name"
)

student_id = st.sidebar.text_input(
    "Student ID"
)

exam_name = st.sidebar.text_input(
    "Exam Name"
)

st.sidebar.divider()

st.sidebar.info(
    "Input Mode: Pre-recorded Video"
)


# =========================================================
# 6. MAIN HEADER
# =========================================================

st.title("AI-Based Exam Cheating Detection System")

st.caption(
    "Advanced Computer Vision Based Examination Monitoring"
)

st.divider()


# =========================================================
# 7. LIVE MONITORING
# =========================================================

if page == "Live Monitoring":

    st.subheader("📹 Examination Monitoring")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Face Detection", "Active")
    c2.metric("Head Pose", "Active")
    c3.metric("Eye Tracking", "Active")
    c4.metric("YOLO Detection", "Active")

    st.divider()

    st.subheader("Upload Examination Video")

    uploaded_file = st.file_uploader(
        "Choose video file",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_file:

        st.success(
            f"Uploaded: {uploaded_file.name}"
        )

        st.video(uploaded_file)

        st.divider()

        # Detection settings

        confidence_threshold = st.slider(
            "Face Detection Confidence",
            0.1,
            0.9,
            0.5,
            0.05
        )

        head_threshold = st.slider(
            "Head Movement Threshold",
            10,
            35,
            15
        )

        eye_sensitivity = st.slider(
            "Eye Gaze Sensitivity",
            0.10,
            0.35,
            0.18,
            0.01
        )

        phone_confidence = st.slider(
            "YOLO Phone Detection Confidence",
            0.10,
            0.90,
            0.40,
            0.05
        )

        start_detection = st.button(
            "🚀 Start Complete AI Detection",
            type="primary",
            use_container_width=True
        )

        if start_detection:

            temp_path = None
            cap = None

            detector = None
            head_detector = None
            eye_tracker = None
            phone_detector = None

            try:

                # -----------------------------------------
                # SAVE VIDEO
                # -----------------------------------------

                suffix = os.path.splitext(
                    uploaded_file.name
                )[1].lower()

                if not suffix:
                    suffix = ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getbuffer()
                    )

                    temp_path = temp_file.name

                # -----------------------------------------
                # OPEN VIDEO
                # -----------------------------------------

                cap = cv2.VideoCapture(temp_path)

                if not cap.isOpened():
                    raise ValueError(
                        "Unable to open uploaded video."
                    )

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                fps = cap.get(
                    cv2.CAP_PROP_FPS
                )

                if total_frames <= 0:
                    raise ValueError(
                        "Video has no readable frames."
                    )

                if fps <= 0:
                    fps = 25

                # -----------------------------------------
                # INITIALIZE AI MODELS
                # -----------------------------------------

                with st.spinner(
                    "Loading all AI detection models..."
                ):

                    detector = FaceDetector(
                        min_confidence=confidence_threshold
                    )

                    head_detector = HeadPoseDetector(
                        threshold=head_threshold
                    )

                    eye_tracker = EyeTracker(
                        min_detection_confidence=confidence_threshold,
                        min_tracking_confidence=confidence_threshold,
                        gaze_threshold=eye_sensitivity
                    )

                    phone_detector = PhoneDetector(
                        confidence_threshold=phone_confidence
                    )

                    activity_analyzer = SuspiciousActivityAnalyzer(
                        window_seconds=30
                    )

                st.success(
                    "All five AI modules initialized!"
                )

                # -----------------------------------------
                # PROCESSING UI
                # -----------------------------------------

                st.subheader("🔍 Live AI Analysis")

                frame_placeholder = st.empty()
                status_placeholder = st.empty()

                progress_bar = st.progress(0)

                # Face metrics

                st.subheader("Face Detection")

                f1, f2, f3 = st.columns(3)

                face_metric = f1.empty()
                no_face_metric = f2.empty()
                multiple_face_metric = f3.empty()

                # Head metrics

                st.subheader("Head Pose Detection")

                h1, h2, h3 = st.columns(3)

                head_center_metric = h1.empty()
                head_left_metric = h2.empty()
                head_right_metric = h3.empty()

                # Eye metrics

                st.subheader("Eye Tracking")

                e1, e2, e3 = st.columns(3)

                eye_center_metric = e1.empty()
                eye_left_metric = e2.empty()
                eye_right_metric = e3.empty()

                # Phone metrics

                st.subheader("YOLO Mobile Phone Detection")

                p1, p2 = st.columns(2)

                phone_frames_metric = p1.empty()
                phone_count_metric = p2.empty()

                # Phase 7 metrics

                st.divider()

                st.subheader(
                    "🧠 Suspicious Activity Analysis"
                )

                s1, s2, s3 = st.columns(3)

                suspicion_metric = s1.empty()
                risk_metric = s2.empty()
                event_metric = s3.empty()

                alert_placeholder = st.empty()

                # -----------------------------------------
                # COUNTERS
                # -----------------------------------------

                frame_number = 0

                no_face_frames = 0
                multiple_face_frames = 0
                single_face_frames = 0

                phone_frames = 0
                total_phone_detections = 0

                head_counts = {
                    "Looking Center": 0,
                    "Looking Left": 0,
                    "Looking Right": 0,
                    "Looking Up": 0,
                    "Looking Down": 0
                }

                eye_counts = {
                    "Looking Center": 0,
                    "Looking Left": 0,
                    "Looking Right": 0,
                    "Looking Up": 0,
                    "Looking Down": 0
                }

                current_logs = []

                final_score = 0
                final_risk = "Low"
                maximum_score = 0
                high_risk_samples = 0
                last_analysis_second = -1

                score_history = []
                risk_history = []

                analysis_epoch_start = time.time()

                # -----------------------------------------
                # VIDEO PROCESSING LOOP
                # -----------------------------------------

                while cap.isOpened():

                    ret, frame = cap.read()

                    if not ret:
                        break

                    frame_number += 1

                    timestamp = round(
                        frame_number / fps,
                        2
                    )

                    # FACE DETECTION

                    processed_frame, face_count = (
                        detector.detect_faces(frame)
                    )

                    head_results = []
                    eye_results = []

                    # HEAD POSE + EYE TRACKING

                    if face_count > 0:

                        processed_frame, head_results = (
                            head_detector.analyze(
                                processed_frame
                            )
                        )

                        processed_frame, eye_results = (
                            eye_tracker.analyze(
                                processed_frame
                            )
                        )

                    # PHONE DETECTION

                    processed_frame, phone_results = (
                        phone_detector.detect(
                            processed_frame
                        )
                    )

                    # FACE COUNTS AND LOGS

                    if face_count == 0:

                        no_face_frames += 1

                        current_logs.append({
                            "Student Name": student_name,
                            "Student ID": student_id,
                            "Exam Name": exam_name,
                            "Frame": frame_number,
                            "Timestamp": timestamp,
                            "Activity": "No Face Detected",
                            "Face Count": face_count,
                            "Head Direction": "N/A",
                            "Eye Direction": "N/A",
                            "Phone Confidence": None
                        })

                    elif face_count > 1:

                        multiple_face_frames += 1

                        current_logs.append({
                            "Student Name": student_name,
                            "Student ID": student_id,
                            "Exam Name": exam_name,
                            "Frame": frame_number,
                            "Timestamp": timestamp,
                            "Activity": "Multiple Faces Detected",
                            "Face Count": face_count,
                            "Head Direction": "N/A",
                            "Eye Direction": "N/A",
                            "Phone Confidence": None
                        })

                    else:

                        single_face_frames += 1

                    # HEAD POSE COUNTS

                    for head in head_results:

                        direction = head["direction"]

                        if direction in head_counts:
                            head_counts[direction] += 1

                        if direction != "Looking Center":

                            current_logs.append({
                                "Student Name": student_name,
                                "Student ID": student_id,
                                "Exam Name": exam_name,
                                "Frame": frame_number,
                                "Timestamp": timestamp,
                                "Activity": "Head Movement",
                                "Face Count": face_count,
                                "Head Direction": direction,
                                "Eye Direction": "N/A",
                                "Phone Confidence": None
                            })

                    # EYE TRACKING COUNTS

                    for eye in eye_results:

                        direction = eye["direction"]

                        if direction in eye_counts:
                            eye_counts[direction] += 1

                        if direction != "Looking Center":

                            current_logs.append({
                                "Student Name": student_name,
                                "Student ID": student_id,
                                "Exam Name": exam_name,
                                "Frame": frame_number,
                                "Timestamp": timestamp,
                                "Activity": "Eye Movement",
                                "Face Count": face_count,
                                "Head Direction": "N/A",
                                "Eye Direction": direction,
                                "Phone Confidence": None
                            })

                    # PHONE DETECTION COUNTS

                    if phone_results:

                        phone_frames += 1

                        total_phone_detections += len(
                            phone_results
                        )

                        for phone in phone_results:

                            current_logs.append({
                                "Student Name": student_name,
                                "Student ID": student_id,
                                "Exam Name": exam_name,
                                "Frame": frame_number,
                                "Timestamp": timestamp,
                                "Activity": "Mobile Phone Detected",
                                "Face Count": face_count,
                                "Head Direction": "N/A",
                                "Eye Direction": "N/A",
                                "Phone Confidence": phone["confidence"]
                            })

                    # =====================================
                    # PHASE 7: SUSPICIOUS ACTIVITY ENGINE
                    # =====================================

                    current_video_second = int(timestamp)

                    if current_video_second != last_analysis_second:

                        last_analysis_second = current_video_second

                        normalized_head_results = []

                        for head in head_results:

                            direction = head.get(
                                "direction",
                                "Looking Center"
                            )

                            if direction == "Looking Center":
                                direction = "Center"

                            elif direction.startswith("Looking "):
                                direction = direction.replace(
                                    "Looking ",
                                    "",
                                    1
                                )

                            normalized_head_results.append({
                                **head,
                                "direction": direction
                            })

                        normalized_eye_results = []

                        for eye in eye_results:

                            direction = eye.get(
                                "direction",
                                "Looking Center"
                            )

                            if direction == "Center":
                                direction = "Looking Center"

                            normalized_eye_results.append({
                                **eye,
                                "direction": direction
                            })

                        analysis_result = activity_analyzer.analyze(
                            face_count=face_count,
                            head_results=normalized_head_results,
                            eye_results=normalized_eye_results,
                            phone_detections=phone_results,
                            timestamp=(
                                analysis_epoch_start + timestamp
                            )
                        )

                        final_score = analysis_result[
                            "suspicion_score"
                        ]

                        final_risk = analysis_result[
                            "risk_level"
                        ]

                        maximum_score = max(
                            maximum_score,
                            final_score
                        )

                        if final_risk == "High":
                            high_risk_samples += 1

                        score_history.append({
                            "Video Timestamp (seconds)": timestamp,
                            "Suspicion Score": final_score
                        })

                        risk_history.append({
                            "Video Timestamp (seconds)": timestamp,
                            "Risk Level": final_risk
                        })

                        for event in analysis_result["new_events"]:

                            current_logs.append({
                                "Student Name": student_name,
                                "Student ID": student_id,
                                "Exam Name": exam_name,
                                "Frame": frame_number,
                                "Timestamp": timestamp,
                                "Activity": "Phase 7 Alert: " + event,
                                "Face Count": face_count,
                                "Head Direction": "N/A",
                                "Eye Direction": "N/A",
                                "Phone Confidence": None
                            })

                        suspicion_metric.metric(
                            "Suspicion Score",
                            f"{final_score}/100"
                        )

                        risk_metric.metric(
                            "Risk Level",
                            final_risk
                        )

                        event_metric.metric(
                            "Events in Analysis Window",
                            analysis_result["total_events"]
                        )

                        if analysis_result["review_required"]:

                            alert_placeholder.error(
                                "🚨 High-risk activity pattern detected. "
                                "Human review is recommended."
                            )

                        elif final_risk == "Medium":

                            alert_placeholder.warning(
                                "⚠️ Suspicious activity indicators detected. "
                                "Please review the recording."
                            )

                        else:

                            alert_placeholder.success(
                                "No high-risk pattern detected in the "
                                "current analysis window."
                            )

                    # -----------------------------------------
                    # UPDATE DISPLAY
                    # -----------------------------------------

                    if frame_number % 3 == 0 or frame_number == 1:

                        frame_placeholder.image(
                            cv2.cvtColor(
                                processed_frame,
                                cv2.COLOR_BGR2RGB
                            ),
                            channels="RGB",
                            use_container_width=True
                        )

                        face_metric.metric(
                            "Current Faces",
                            face_count
                        )

                        no_face_metric.metric(
                            "No Face Frames",
                            no_face_frames
                        )

                        multiple_face_metric.metric(
                            "Multiple Face Frames",
                            multiple_face_frames
                        )

                        head_center_metric.metric(
                            "Head Center",
                            head_counts["Looking Center"]
                        )

                        head_left_metric.metric(
                            "Head Left",
                            head_counts["Looking Left"]
                        )

                        head_right_metric.metric(
                            "Head Right",
                            head_counts["Looking Right"]
                        )

                        eye_center_metric.metric(
                            "Eye Center",
                            eye_counts["Looking Center"]
                        )

                        eye_left_metric.metric(
                            "Eye Left",
                            eye_counts["Looking Left"]
                        )

                        eye_right_metric.metric(
                            "Eye Right",
                            eye_counts["Looking Right"]
                        )

                        phone_frames_metric.metric(
                            "Frames With Phone",
                            phone_frames
                        )

                        phone_count_metric.metric(
                            "Total Phone Detections",
                            total_phone_detections
                        )

                        progress_bar.progress(
                            min(
                                frame_number / total_frames,
                                1.0
                            )
                        )

                        status_placeholder.info(
                            f"Processing frame {frame_number} "
                            f"of {total_frames}"
                        )

                # -----------------------------------------
                # PROCESSING COMPLETED
                # -----------------------------------------

                progress_bar.progress(1.0)

                st.session_state.activity_logs.extend(
                    current_logs
                )

                st.session_state.score_history = score_history
                st.session_state.risk_history = risk_history

                # -----------------------------------------
                # SAVE EXAM SUMMARY
                # -----------------------------------------

                completed_at = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                summary = {
                    "Exam ID": (
                        f"EXAM-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
                    ),
                    "Exam Date": completed_at,
                    "Video File": uploaded_file.name,
                    "Student Name": student_name,
                    "Student ID": student_id,
                    "Exam Name": exam_name,
                    "Total Frames": frame_number,
                    "Single Face Frames": single_face_frames,
                    "No Face Frames": no_face_frames,
                    "Multiple Face Frames": multiple_face_frames,
                    "Phone Frames": phone_frames,
                    "Total Phone Detections": total_phone_detections,
                    "Video FPS": round(fps, 2),
                    "Final Suspicion Score": final_score,
                    "Maximum Suspicion Score": maximum_score,
                    "Final Risk Level": final_risk,
                    "High Risk Samples": high_risk_samples
                }

                for direction, count in head_counts.items():

                    summary[
                        "Head - " + direction
                    ] = count

                for direction, count in eye_counts.items():

                    summary[
                        "Eye - " + direction
                    ] = count

                # Save latest report
                st.session_state.processing_summary = summary

                # Phase 9: Save exam in history
                st.session_state.exam_history.append(summary.copy())

                # -----------------------------------------
                # FINAL RESULTS
                # -----------------------------------------

                st.success(
                    "Complete AI video analysis finished successfully!"
                )

                st.divider()

                st.subheader("📊 Face Detection Summary")

                a, b, c = st.columns(3)

                a.metric("Single Face", single_face_frames)
                b.metric("No Face", no_face_frames)
                c.metric("Multiple Faces", multiple_face_frames)

                st.divider()

                st.subheader("🧭 Head Pose Analysis")

                st.dataframe(
                    pd.DataFrame([
                        {
                            "Direction": direction,
                            "Frames": count
                        }
                        for direction, count in head_counts.items()
                    ]),
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()

                st.subheader("👁️ Eye Tracking Analysis")

                st.dataframe(
                    pd.DataFrame([
                        {
                            "Direction": direction,
                            "Frames": count
                        }
                        for direction, count in eye_counts.items()
                    ]),
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()

                st.subheader("📱 Mobile Phone Detection")

                p1, p2 = st.columns(2)

                p1.metric("Frames With Phone", phone_frames)
                p2.metric("Total Phone Detections", total_phone_detections)

                if phone_frames > 0:

                    st.warning(
                        "Mobile phone detections were found. "
                        "Please review the video evidence."
                    )

                else:

                    st.success(
                        "No mobile phone detections found."
                    )

                # Phase 7 final summary

                st.divider()

                st.subheader(
                    "🧠 Suspicious Activity Analysis"
                )

                r1, r2, r3 = st.columns(3)

                r1.metric(
                    "Final Suspicion Score",
                    f"{final_score}/100"
                )

                r2.metric(
                    "Maximum Suspicion Score",
                    f"{maximum_score}/100"
                )

                r3.metric(
                    "Final Risk Level",
                    final_risk
                )

                if final_risk == "High":

                    st.error(
                        "High-risk indicators detected. "
                        "Human review is required."
                    )

                elif final_risk == "Medium":

                    st.warning(
                        "Medium-risk activity indicators detected. "
                        "Manual review is recommended."
                    )

                else:

                    st.success(
                        "No high-risk pattern was identified in the "
                        "final analysis window."
                    )

                st.caption(
                    "Suspicion scores are indicators based on detected "
                    "behaviour patterns. They are not proof of cheating."
                )

                if score_history:

                    st.subheader(
                        "📈 Suspicion Score Timeline"
                    )

                    score_df = pd.DataFrame(score_history)

                    st.line_chart(
                        score_df.set_index(
                            "Video Timestamp (seconds)"
                        )["Suspicion Score"]
                    )

                if risk_history:

                    st.subheader(
                        "📋 Risk Level History"
                    )

                    st.dataframe(
                        pd.DataFrame(risk_history),
                        use_container_width=True,
                        hide_index=True
                    )

                st.subheader(
                    "📝 Complete Activity Log"
                )

                if current_logs:

                    st.dataframe(
                        pd.DataFrame(current_logs),
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.info(
                        "No activity events were logged."
                    )

                st.info(
                    "AI detections are indicators only and are "
                    "not proof of cheating. Human review is required."
                )

            except Exception as e:

                st.error(
                    f"Detection error: {e}"
                )

                st.exception(e)

            finally:

                if cap is not None:
                    cap.release()

                if detector is not None and hasattr(detector, "close"):
                    detector.close()

                if head_detector is not None and hasattr(head_detector, "close"):
                    head_detector.close()

                if eye_tracker is not None:
                    eye_tracker.close()

                if phone_detector is not None:
                    phone_detector.close()

                if temp_path and os.path.exists(temp_path):

                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass

    else:

        st.info(
            "Upload an examination video to begin monitoring."
        )


# =========================================================
# 8. PHASE 9: ADVANCED DASHBOARD
# =========================================================

elif page == "Advanced Dashboard":

    st.title("📊 Advanced Analytics Dashboard")

    st.caption(
        "Student-wise examination performance, risk analytics "
        "and detailed detection statistics."
    )

    exams = st.session_state.exam_history

    if not exams:

        st.info(
            "No exam records available yet. "
            "Process an examination video from Live Monitoring "
            "to populate the dashboard."
        )

    else:

        exam_df = pd.DataFrame(exams)

        # -----------------------------------------
        # DASHBOARD FILTERS
        # -----------------------------------------

        st.subheader("Dashboard Filters")

        filter_col1, filter_col2 = st.columns(2)

        student_options = sorted(
            exam_df["Student ID"].fillna(
                "Not Provided"
            ).astype(str).unique().tolist()
        )

        exam_options = sorted(
            exam_df["Exam Name"].fillna(
                "Not Provided"
            ).astype(str).unique().tolist()
        )

        with filter_col1:

            selected_student = st.selectbox(
                "Filter by Student",
                ["All Students"] + student_options
            )

        with filter_col2:

            selected_exam = st.selectbox(
                "Filter by Exam",
                ["All Exams"] + exam_options
            )

        filtered_df = exam_df.copy()

        if selected_student != "All Students":

            filtered_df = filtered_df[
                filtered_df["Student ID"].fillna(
                    "Not Provided"
                ).astype(str) == selected_student
            ]

        if selected_exam != "All Exams":

            filtered_df = filtered_df[
                filtered_df["Exam Name"].fillna(
                    "Not Provided"
                ).astype(str) == selected_exam
            ]

        st.divider()

        # -----------------------------------------
        # TOP LEVEL METRICS
        # -----------------------------------------

        st.subheader("Overall Statistics")

        total_exams = len(filtered_df)

        unique_students = filtered_df[
            "Student ID"
        ].fillna("Not Provided").nunique()

        average_score = filtered_df[
            "Final Suspicion Score"
        ].mean()

        high_risk_exams = len(
            filtered_df[
                filtered_df["Final Risk Level"] == "High"
            ]
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Total Exams",
            total_exams
        )

        m2.metric(
            "Unique Students",
            unique_students
        )

        m3.metric(
            "Average Suspicion Score",
            f"{average_score:.1f}/100"
        )

        m4.metric(
            "High Risk Exams",
            high_risk_exams
        )

        st.divider()

        # -----------------------------------------
        # RISK ANALYTICS
        # -----------------------------------------

        st.subheader("🚦 Risk Analytics")

        risk_distribution = (
            filtered_df["Final Risk Level"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High"],
                fill_value=0
            )
        )

        risk_col1, risk_col2 = st.columns(2)

        with risk_col1:

            st.markdown("**Risk Level Distribution**")

            st.bar_chart(
                risk_distribution
            )

        with risk_col2:

            st.markdown("**Risk Distribution Details**")

            risk_table = pd.DataFrame({
                "Risk Level": risk_distribution.index,
                "Number of Exams": risk_distribution.values
            })

            st.dataframe(
                risk_table,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # -----------------------------------------
        # SUSPICION SCORE ANALYTICS
        # -----------------------------------------

        st.subheader("📈 Suspicion Score Analytics")

        score_chart_df = filtered_df[
            [
                "Exam ID",
                "Student Name",
                "Final Suspicion Score",
                "Maximum Suspicion Score"
            ]
        ].copy()

        st.markdown("**Final Suspicion Score by Exam**")

        st.bar_chart(
            score_chart_df.set_index(
                "Exam ID"
            )[["Final Suspicion Score"]]
        )

        st.markdown("**Maximum Suspicion Score by Exam**")

        st.bar_chart(
            score_chart_df.set_index(
                "Exam ID"
            )[["Maximum Suspicion Score"]]
        )

        st.divider()

        # -----------------------------------------
        # FACE DETECTION ANALYTICS
        # -----------------------------------------

        st.subheader("👤 Face Detection Analytics")

        face_metrics = pd.DataFrame({
            "Detection Type": [
                "Single Face Frames",
                "No Face Frames",
                "Multiple Face Frames"
            ],
            "Total Frames": [
                filtered_df["Single Face Frames"].sum(),
                filtered_df["No Face Frames"].sum(),
                filtered_df["Multiple Face Frames"].sum()
            ]
        })

        face_col1, face_col2 = st.columns(2)

        with face_col1:

            st.bar_chart(
                face_metrics.set_index(
                    "Detection Type"
                )
            )

        with face_col2:

            st.dataframe(
                face_metrics,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # -----------------------------------------
        # HEAD POSE ANALYTICS
        # -----------------------------------------

        st.subheader("🧭 Head Pose Analytics")

        head_directions = [
            "Looking Center",
            "Looking Left",
            "Looking Right",
            "Looking Up",
            "Looking Down"
        ]

        head_data = []

        for direction in head_directions:

            column = "Head - " + direction

            head_data.append({
                "Direction": direction,
                "Total Frames": filtered_df[column].sum()
            })

        head_df = pd.DataFrame(head_data)

        h1, h2 = st.columns(2)

        with h1:

            st.bar_chart(
                head_df.set_index("Direction")
            )

        with h2:

            st.dataframe(
                head_df,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # -----------------------------------------
        # EYE TRACKING ANALYTICS
        # -----------------------------------------

        st.subheader("👁️ Eye Tracking Analytics")

        eye_data = []

        for direction in head_directions:

            column = "Eye - " + direction

            eye_data.append({
                "Direction": direction,
                "Total Frames": filtered_df[column].sum()
            })

        eye_df = pd.DataFrame(eye_data)

        e1, e2 = st.columns(2)

        with e1:

            st.bar_chart(
                eye_df.set_index("Direction")
            )

        with e2:

            st.dataframe(
                eye_df,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # -----------------------------------------
        # PHONE DETECTION ANALYTICS
        # -----------------------------------------

        st.subheader("📱 Phone Detection Analytics")

        phone_frames_total = filtered_df[
            "Phone Frames"
        ].sum()

        phone_detections_total = filtered_df[
            "Total Phone Detections"
        ].sum()

        p1, p2 = st.columns(2)

        p1.metric(
            "Total Frames With Phone",
            int(phone_frames_total)
        )

        p2.metric(
            "Total Phone Detections",
            int(phone_detections_total)
        )

        phone_chart = filtered_df[
            ["Exam ID", "Phone Frames"]
        ].copy()

        st.bar_chart(
            phone_chart.set_index("Exam ID")
        )

        st.divider()

        # -----------------------------------------
        # STUDENT-WISE REPORTS
        # -----------------------------------------

        st.subheader("🎓 Student-wise Performance")

        student_statistics = get_student_statistics(
            filtered_df.to_dict("records")
        )

        student_df = pd.DataFrame(
            student_statistics
        )

        if not student_df.empty:

            st.dataframe(
                student_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇️ Download Student-wise Report",
                data=student_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="student_wise_report.csv",
                mime="text/csv"
            )

        st.divider()

        # -----------------------------------------
        # EXAM HISTORY
        # -----------------------------------------

        st.subheader("📚 Complete Exam History")

        history_columns = [
            "Exam ID",
            "Exam Date",
            "Student Name",
            "Student ID",
            "Exam Name",
            "Total Frames",
            "Final Suspicion Score",
            "Maximum Suspicion Score",
            "Final Risk Level"
        ]

        history_df = filtered_df[
            history_columns
        ].copy()

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Complete Exam History",
            data=history_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="complete_exam_history.csv",
            mime="text/csv"
        )

        st.divider()

        # -----------------------------------------
        # INCIDENT HISTORY
        # -----------------------------------------

        st.subheader("🚨 Incident History")

        all_logs = st.session_state.activity_logs

        if all_logs:

            incident_df = pd.DataFrame(all_logs)

            if selected_student != "All Students":

                incident_df = incident_df[
                    incident_df["Student ID"].fillna(
                        "Not Provided"
                    ).astype(str) == selected_student
                ]

            incident_types = incident_df[
                "Activity"
            ].value_counts()

            incident_col1, incident_col2 = st.columns(2)

            with incident_col1:

                st.markdown("**Activity Frequency**")

                st.bar_chart(
                    incident_types
                )

            with incident_col2:

                st.markdown("**Incident Statistics**")

                st.metric(
                    "Total Logged Activities",
                    len(incident_df)
                )

                st.metric(
                    "Unique Activity Types",
                    incident_df["Activity"].nunique()
                )

            st.markdown("**Detailed Incident Records**")

            st.dataframe(
                incident_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇️ Download Incident History",
                data=incident_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="incident_history.csv",
                mime="text/csv"
            )

        else:

            st.info(
                "No incident records available."
            )

        st.divider()

        st.caption(
            "Dashboard analytics are based on processed examination "
            "videos. Suspicion scores are indicators and not proof "
            "of cheating. All results require human review."
        )


# =========================================================
# 9. ACTIVITY LOGS
# =========================================================

elif page == "Activity Logs":

    st.subheader("📋 Examination Activity Logs")

    logs = st.session_state.activity_logs

    if logs:

        df = pd.DataFrame(logs)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Activity Logs",
            data=df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="exam_activity_logs.csv",
            mime="text/csv"
        )

        if st.button("Clear Activity Logs"):

            st.session_state.activity_logs = []

            st.rerun()

    else:

        st.info(
            "No activity logs available."
        )


# =========================================================
# 10. EXAM REPORTS
# =========================================================

elif page == "Exam Reports":

    st.subheader("📊 Examination Reports")

    summary = st.session_state.processing_summary

    if summary:

        st.write(
            "**Student Name:**",
            summary["Student Name"] or "Not provided"
        )

        st.write(
            "**Student ID:**",
            summary["Student ID"] or "Not provided"
        )

        st.write(
            "**Exam Name:**",
            summary["Exam Name"] or "Not provided"
        )

        st.write(
            "**Exam Date:**",
            summary["Exam Date"]
        )

        st.write(
            "**Exam ID:**",
            summary["Exam ID"]
        )

        st.divider()

        st.subheader("Overall Results")

        a, b, c, d = st.columns(4)

        a.metric(
            "Total Frames",
            summary["Total Frames"]
        )

        b.metric(
            "No Face",
            summary["No Face Frames"]
        )

        c.metric(
            "Multiple Faces",
            summary["Multiple Face Frames"]
        )

        d.metric(
            "Phone Frames",
            summary["Phone Frames"]
        )

        st.divider()

        st.subheader("Head Pose Report")

        st.dataframe(
            pd.DataFrame([
                {
                    "Direction": direction,
                    "Frames": summary["Head - " + direction]
                }
                for direction in [
                    "Looking Center",
                    "Looking Left",
                    "Looking Right",
                    "Looking Up",
                    "Looking Down"
                ]
            ]),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Eye Tracking Report")

        st.dataframe(
            pd.DataFrame([
                {
                    "Direction": direction,
                    "Frames": summary["Eye - " + direction]
                }
                for direction in [
                    "Looking Center",
                    "Looking Left",
                    "Looking Right",
                    "Looking Up",
                    "Looking Down"
                ]
            ]),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Phone Detection Report")

        st.metric(
            "Total Phone Detections",
            summary["Total Phone Detections"]
        )

        st.metric(
            "Frames With Phone",
            summary["Phone Frames"]
        )

        st.divider()

        st.subheader(
            "🧠 Suspicious Activity Report"
        )

        x1, x2, x3, x4 = st.columns(4)

        x1.metric(
            "Final Score",
            f'{summary["Final Suspicion Score"]}/100'
        )

        x2.metric(
            "Maximum Score",
            f'{summary["Maximum Suspicion Score"]}/100'
        )

        x3.metric(
            "Risk Level",
            summary["Final Risk Level"]
        )

        x4.metric(
            "High Risk Samples",
            summary["High Risk Samples"]
        )

        if st.session_state.score_history:

            st.subheader(
                "Suspicion Score Timeline"
            )

            report_score_df = pd.DataFrame(
                st.session_state.score_history
            )

            st.line_chart(
                report_score_df.set_index(
                    "Video Timestamp (seconds)"
                )["Suspicion Score"]
            )

        if st.session_state.risk_history:

            st.subheader(
                "Risk Level History"
            )

            st.dataframe(
                pd.DataFrame(
                    st.session_state.risk_history
                ),
                use_container_width=True,
                hide_index=True
            )

        st.download_button(
            "⬇️ Download Complete Exam Report",
            data=pd.DataFrame([summary]).to_csv(
                index=False
            ).encode("utf-8"),
            file_name="complete_exam_report.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "Process a video first to generate an examination report."
        )


# =========================================================
# 11. SETTINGS
# =========================================================

elif page == "Settings":

    st.subheader("⚙️ System Configuration")

    st.markdown("### Active AI Modules")

    modules = [
        "Face Detection - MediaPipe",
        "Head Pose Estimation - OpenCV",
        "Eye Tracking - MediaPipe Face Mesh",
        "Mobile Phone Detection - YOLOv8",
        "Suspicious Activity Analysis - Phase 7",
        "Advanced Dashboard - Phase 9"
    ]

    for module in modules:
        st.success(module)

    st.divider()

    st.markdown("### Suspicious Activity Analysis")

    st.write(
        "The system analyzes repeated behaviour patterns "
        "within a 30-second video window."
    )

    st.write(
        "Suspicion scores are calculated using event frequency "
        "and predefined activity weights."
    )

    st.divider()

    st.markdown("### Advanced Dashboard")

    st.write(
        "The dashboard provides student-wise examination reports, "
        "risk analytics, detection statistics and incident history."
    )

    st.write(
        "Exam history is currently maintained in Streamlit session "
        "memory and is cleared when the application session resets."
    )

    st.divider()

    st.markdown("### Future Modules")

    st.write("Evidence Capture")
    st.write("Persistent Database Storage")
    st.write("Deployment")

    st.info(
        "All results require human verification. "
        "The system does not automatically determine cheating."
    )


# =========================================================
# 12. FOOTER
# =========================================================

st.divider()

st.caption(
    "AI-Based Exam Cheating Detection System | "
    "Computer Vision | MediaPipe | YOLOv8"
)
