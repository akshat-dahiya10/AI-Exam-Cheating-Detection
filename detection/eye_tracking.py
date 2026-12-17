
import cv2
import mediapipe as mp
import numpy as np


class EyeTracker:
    """
    Eye tracking using MediaPipe Face Mesh and iris landmarks.

    Estimates gaze direction:
    Looking Center, Left, Right, Up, Down.

    These are approximate visual estimates, not proof of cheating.
    """

    def __init__(
        self,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        gaze_threshold=0.18
    ):
        self.gaze_threshold = gaze_threshold

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # MediaPipe eye and iris landmark indices
        self.right_eye_corners = (33, 133)
        self.left_eye_corners = (362, 263)

        self.right_iris = [468, 469, 470, 471, 472]
        self.left_iris = [473, 474, 475, 476, 477]

        self.right_eye_vertical = (159, 145)
        self.left_eye_vertical = (386, 374)

    def _point(self, landmarks, index, width, height):
        landmark = landmarks[index]

        return (
            int(landmark.x * width),
            int(landmark.y * height)
        )

    def _iris_center(self, landmarks, indices, width, height):
        points = [
            self._point(landmarks, index, width, height)
            for index in indices
        ]

        center_x = int(np.mean([p[0] for p in points]))
        center_y = int(np.mean([p[1] for p in points]))

        return center_x, center_y

    def _horizontal_ratio(self, landmarks, corners, iris, width, height):
        x1, _ = self._point(
            landmarks, corners[0], width, height
        )

        x2, _ = self._point(
            landmarks, corners[1], width, height
        )

        iris_x, _ = self._iris_center(
            landmarks, iris, width, height
        )

        eye_width = abs(x2 - x1)

        if eye_width == 0:
            return 0.5

        return (iris_x - min(x1, x2)) / eye_width

    def _vertical_ratio(self, landmarks, eyelids, iris, width, height):
        _, y1 = self._point(
            landmarks, eyelids[0], width, height
        )

        _, y2 = self._point(
            landmarks, eyelids[1], width, height
        )

        _, iris_y = self._iris_center(
            landmarks, iris, width, height
        )

        eye_height = abs(y2 - y1)

        if eye_height == 0:
            return 0.5

        return (iris_y - min(y1, y2)) / eye_height

    def _classify_gaze(self, horizontal, vertical):
        low = 0.5 - self.gaze_threshold
        high = 0.5 + self.gaze_threshold

        if horizontal < low:
            return "Looking Left"

        if horizontal > high:
            return "Looking Right"

        if vertical < low:
            return "Looking Up"

        if vertical > high:
            return "Looking Down"

        return "Looking Center"

    def analyze(self, frame):
        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = self.face_mesh.process(rgb_frame)

        eye_results = []

        if not results.multi_face_landmarks:
            return frame, eye_results

        for face_landmarks in results.multi_face_landmarks:

            landmarks = face_landmarks.landmark

            # Calculate both iris centers
            right_iris_center = self._iris_center(
                landmarks,
                self.right_iris,
                width,
                height
            )

            left_iris_center = self._iris_center(
                landmarks,
                self.left_iris,
                width,
                height
            )

            # Calculate horizontal gaze ratios
            right_horizontal = self._horizontal_ratio(
                landmarks,
                self.right_eye_corners,
                self.right_iris,
                width,
                height
            )

            left_horizontal = self._horizontal_ratio(
                landmarks,
                self.left_eye_corners,
                self.left_iris,
                width,
                height
            )

            # Calculate vertical gaze ratios
            right_vertical = self._vertical_ratio(
                landmarks,
                self.right_eye_vertical,
                self.right_iris,
                width,
                height
            )

            left_vertical = self._vertical_ratio(
                landmarks,
                self.left_eye_vertical,
                self.left_iris,
                width,
                height
            )

            horizontal = (
                right_horizontal + left_horizontal
            ) / 2

            vertical = (
                right_vertical + left_vertical
            ) / 2

            # Classify eye direction
            direction = self._classify_gaze(
                horizontal,
                vertical
            )

            # Draw iris tracking points
            for center in [
                right_iris_center,
                left_iris_center
            ]:

                cv2.circle(
                    frame,
                    center,
                    4,
                    (0, 255, 0),
                    -1
                )

            # Display gaze direction
            cv2.putText(
                frame,
                f"Eye Gaze: {direction}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            eye_results.append({
                "direction": direction,
                "horizontal_ratio": round(horizontal, 3),
                "vertical_ratio": round(vertical, 3)
            })

        return frame, eye_results

    def close(self):
        if self.face_mesh is not None:
            self.face_mesh.close()
