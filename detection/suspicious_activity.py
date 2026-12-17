
from collections import deque
from datetime import datetime


class SuspiciousActivityAnalyzer:
    """
    Analyzes repeated detection events over time.
    Generates suspicion scores and human-review alerts.
    """

    def __init__(self, window_seconds=30):
        self.window_seconds = window_seconds
        self.events = deque()
        self.last_alerts = {}

        self.weights = {
            "head_movement": 10,
            "eye_movement": 8,
            "phone_detected": 35,
            "no_face": 15,
            "multiple_faces": 25,
        }

    def _add_event(self, event_type, timestamp, details=""):
        self.events.append({
            "type": event_type,
            "timestamp": timestamp,
            "details": details
        })

    def _remove_old_events(self, current_time):
        while self.events:
            age = current_time - self.events[0]["timestamp"]

            if age <= self.window_seconds:
                break

            self.events.popleft()

    def analyze(
        self,
        face_count=1,
        head_results=None,
        eye_results=None,
        phone_detections=None,
        timestamp=None
    ):
        if timestamp is None:
            timestamp = datetime.now().timestamp()

        head_results = head_results or []
        eye_results = eye_results or []
        phone_detections = phone_detections or []

        new_events = []

        # Face analysis
        if face_count == 0:
            self._add_event("no_face", timestamp, "No face detected")
            new_events.append("Face missing")

        elif face_count > 1:
            self._add_event(
                "multiple_faces",
                timestamp,
                f"{face_count} faces detected"
            )
            new_events.append("Multiple faces detected")

        # Head movement analysis
        for result in head_results:
            direction = result.get("direction", "Center")

            if direction != "Center":
                self._add_event(
                    "head_movement",
                    timestamp,
                    f"Head turned {direction}"
                )
                new_events.append(f"Head movement: {direction}")

        # Eye movement analysis
        for result in eye_results:
            direction = result.get("direction", "Looking Center")

            if direction != "Looking Center":
                self._add_event(
                    "eye_movement",
                    timestamp,
                    f"Eyes looking {direction}"
                )
                new_events.append(f"Eye movement: {direction}")

        # Phone detection
        for phone in phone_detections:
            confidence = phone.get("confidence", 0)

            self._add_event(
                "phone_detected",
                timestamp,
                f"Phone detected ({confidence:.2f})"
            )
            new_events.append("Mobile phone detected")

        # Remove events outside the analysis window
        self._remove_old_events(timestamp)

        # Calculate suspicion score
        counts = {
            event_type: sum(
                1 for event in self.events
                if event["type"] == event_type
            )
            for event_type in self.weights
        }

        raw_score = sum(
            min(counts[event_type], 5) * weight
            for event_type, weight in self.weights.items()
        )

        score = min(raw_score, 100)

        # Determine risk level
        if score >= 70:
            risk_level = "High"
        elif score >= 35:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        # Build activity summary
        activity_summary = []

        for event_type, count in counts.items():
            if count:
                activity_summary.append({
                    "activity": event_type.replace("_", " ").title(),
                    "count": count
                })

        return {
            "suspicion_score": score,
            "risk_level": risk_level,
            "event_counts": counts,
            "activity_summary": activity_summary,
            "new_events": new_events,
            "total_events": len(self.events),
            "review_required": risk_level == "High"
        }

    def get_event_history(self):
        return [
            {
                "activity": event["type"].replace("_", " ").title(),
                "time": datetime.fromtimestamp(
                    event["timestamp"]
                ).strftime("%H:%M:%S"),
                "details": event["details"]
            }
            for event in self.events
        ]

    def reset(self):
        self.events.clear()
        self.last_alerts.clear()
