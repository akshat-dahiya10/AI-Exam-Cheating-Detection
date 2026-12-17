
import cv2
from ultralytics import YOLO


class PhoneDetector:
    """
    Mobile phone detection using pretrained YOLO.

    COCO class ID 67 = Cell Phone

    Features:
    - Detect mobile phones in video frames.
    - Draw bounding boxes.
    - Display confidence scores.
    - Return structured detection results.
    """

    def __init__(
        self,
        model_path="yolov8n.pt",
        confidence_threshold=0.40
    ):
        self.confidence_threshold = confidence_threshold

        # Load pretrained YOLO model
        self.model = YOLO(model_path)

        # COCO dataset mobile phone class
        self.phone_class_id = 67

    def detect(self, frame):
        """
        Detect mobile phones in a given frame.

        Returns:
            processed_frame
            detections
        """

        processed_frame = frame.copy()
        detections = []

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            classes=[self.phone_class_id],
            verbose=False
        )

        for result in results:

            boxes = result.boxes

            if boxes is None:
                continue

            for box in boxes:

                # Bounding box coordinates
                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                # Confidence score
                confidence = float(
                    box.conf[0].item()
                )

                # Draw bounding box
                cv2.rectangle(
                    processed_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    2
                )

                # Detection label
                label = (
                    f"Mobile Phone: "
                    f"{confidence * 100:.1f}%"
                )

                cv2.putText(
                    processed_frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

                detections.append({
                    "object": "Mobile Phone",
                    "confidence": round(confidence, 4),
                    "bounding_box": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    }
                })

        return processed_frame, detections

    def close(self):
        """
        Release detector resources.
        """
        self.model = None
