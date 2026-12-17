
import cv2
import mediapipe as mp
import numpy as np


class HeadPoseDetector:

    def __init__(self, threshold=15):

        self.threshold = threshold

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # 3D reference points of a generic face model
        self.model_points = np.array([
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -330.0, -65.0),     # Chin
            (-225.0, 170.0, -135.0),  # Left eye corner
            (225.0, 170.0, -135.0),   # Right eye corner
            (-150.0, -150.0, -125.0), # Left mouth corner
            (150.0, -150.0, -125.0)   # Right mouth corner
        ], dtype=np.float64)

        # MediaPipe landmark indexes
        self.landmark_ids = [1, 152, 33, 263, 61, 291]

    def analyze(self, frame):

        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = self.face_mesh.process(rgb_frame)

        detections = []

        if not results.multi_face_landmarks:
            return frame, detections

        # Camera matrix
        focal_length = width

        camera_matrix = np.array([
            [focal_length, 0, width / 2],
            [0, focal_length, height / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion = np.zeros((4, 1))

        for face_landmarks in results.multi_face_landmarks:

            image_points = []

            for landmark_id in self.landmark_ids:

                landmark = face_landmarks.landmark[landmark_id]

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                image_points.append([x, y])

            image_points = np.array(
                image_points,
                dtype=np.float64
            )

            # Estimate head orientation
            success, rotation_vector, translation_vector = (
                cv2.solvePnP(
                    self.model_points,
                    image_points,
                    camera_matrix,
                    distortion,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
            )

            if not success:
                continue

            rotation_matrix, _ = cv2.Rodrigues(
                rotation_vector
            )

            angles = cv2.RQDecomp3x3(
                rotation_matrix
            )[0]

            pitch = float(angles[0])
            yaw = float(angles[1])
            roll = float(angles[2])

            # Classify head direction
            if yaw > self.threshold:
                direction = "Looking Right"

            elif yaw < -self.threshold:
                direction = "Looking Left"

            elif pitch > self.threshold:
                direction = "Looking Down"

            elif pitch < -self.threshold:
                direction = "Looking Up"

            else:
                direction = "Looking Center"

            # Draw facial landmarks
            for point in image_points:

                x, y = point.astype(int)

                cv2.circle(
                    frame,
                    (x, y),
                    3,
                    (255, 255, 0),
                    -1
                )

            # Draw direction label
            color = (
                (0, 255, 0)
                if direction == "Looking Center"
                else (0, 165, 255)
            )

            cv2.putText(
                frame,
                direction,
                (20, 90 + len(detections) * 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            detections.append({
                "direction": direction,
                "yaw": round(yaw, 2),
                "pitch": round(pitch, 2),
                "roll": round(roll, 2)
            })

        return frame, detections

    def close(self):

        self.face_mesh.close()
