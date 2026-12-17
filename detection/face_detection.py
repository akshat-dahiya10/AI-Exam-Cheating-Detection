
import cv2
import mediapipe as mp


class FaceDetector:

    def __init__(self, min_confidence=0.5):

        self.mp_face_detection = mp.solutions.face_detection

        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_confidence
        )

    def detect_faces(self, frame):

        # Convert BGR image to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Run MediaPipe face detection
        results = self.detector.process(rgb_frame)

        face_count = 0

        if results.detections:

            face_count = len(results.detections)

            height, width, _ = frame.shape

            for detection in results.detections:

                bbox = detection.location_data.relative_bounding_box

                x = max(0, int(bbox.xmin * width))
                y = max(0, int(bbox.ymin * height))

                w = int(bbox.width * width)
                h = int(bbox.height * height)

                x2 = min(width - 1, x + w)
                y2 = min(height - 1, y + h)

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Confidence score
                confidence = detection.score[0]

                cv2.putText(
                    frame,
                    f"Face: {confidence:.2f}",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        return frame, face_count

    def close(self):
        self.detector.close()
