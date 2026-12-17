
import cv2
from detection.phone_detection import PhoneDetector

print("Initializing YOLO Phone Detection...")

detector = PhoneDetector(
    confidence_threshold=0.40
)

video_path = input(
    "Enter video path: "
).strip().strip('"')

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Could not open video.")
    detector.close()
    raise SystemExit

frame_count = 0
phone_frames = 0
total_detections = 0

print("Processing started...")
print("Press Q to stop.")

try:
    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        processed_frame, detections = detector.detect(
            frame
        )

        if detections:
            phone_frames += 1
            total_detections += len(detections)

            for detection in detections:
                print(
                    f"Frame {frame_count}: "
                    f"{detection['object']} | "
                    f"Confidence: "
                    f"{detection['confidence'] * 100:.1f}%"
                )

        cv2.imshow(
            "YOLO Mobile Phone Detection",
            processed_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    detector.close()

print("\n========== DETECTION SUMMARY ==========")
print("Processed Frames:", frame_count)
print("Frames with Phone:", phone_frames)
print("Total Phone Detections:", total_detections)
print("=======================================")
