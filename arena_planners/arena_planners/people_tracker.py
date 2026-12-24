"""Give perceived people stable ids and a velocity, using ByteTrack from the `trackers` library."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker, GIoU

BOX_SIZE = 1.0  # m, the square put around each point so the library's box matching works
REFERENCE_RATE = 10.0  # Hz, the tracker counts time in steps of 1 / REFERENCE_RATE
MIN_GIOU = -0.7  # ByteTrackV2's (arXiv 2303.15334) pedestrian threshold


@dataclass
class TrackedPerson:
    id: int
    x: float
    y: float
    vx: float
    vy: float


class PeopleTracker:
    """ByteTrack on map points, matched by GIoU like ByteTrackV2, velocity from its Kalman filter."""

    # Tracking in the map frame (not the sensor frame) so the robot driving does not look like people moving.

    def __init__(self, predict_for: float = 0.1) -> None:
        self.predict_for = predict_for
        self.last_stamp: float | None = None
        self.tracker = ByteTrackTracker(
            lost_track_buffer=30,  # 1 s: the library counts this in 30 fps frames and rescales by frame_rate
            frame_rate=REFERENCE_RATE,
            track_activation_threshold=0.5,  # start a person only from a detection the detector is sure about
            minimum_consecutive_frames=2,  # publish a person once seen in 2 scans in a row
            high_conf_det_threshold=0.6,  # detections of 0.5-0.6 only keep already tracked people alive
            iou=GIoU(),
            minimum_iou_threshold=(MIN_GIOU + 1) / 2,  # the library rescales GIoU from [-1, 1] to [0, 1]
        )

    def update(self, points: np.ndarray, scores: np.ndarray, stamp: float) -> list[TrackedPerson]:
        """Track one scan's map points taken at stamp (s), return the confirmed people, missed ones predicted."""
        if self.last_stamp is not None and stamp < self.last_stamp:
            self.tracker.reset()
        self.last_stamp = stamp
        half = BOX_SIZE / 2
        boxes = np.hstack([points - half, points + half]).reshape(-1, 4)
        detections = sv.Detections(xyxy=boxes, confidence=scores, class_id=np.zeros(len(points), dtype=int))
        tracked = self.tracker.update(detections, timestamp=stamp)
        seen = {} if tracked.tracker_id is None else dict(zip(tracked.tracker_id.tolist(), tracked.xyxy, strict=True))

        people = []
        for track in self.tracker.tracks:
            if track.tracker_id < 0 or track.time_since_update_seconds > self.predict_for + 1e-6:
                continue
            box = seen.get(track.tracker_id, track.get_state_bbox())
            # The library's Kalman filter state: [x1, y1, x2, y2, vx1, vy1, vx2, vy2], velocities per step.
            state = track.state_estimator.kf.state.reshape(-1)
            people.append(
                TrackedPerson(
                    id=int(track.tracker_id) + 1,  # ids start at 1
                    x=float(box[0] + box[2]) / 2,
                    y=float(box[1] + box[3]) / 2,
                    vx=float(state[4] + state[6]) / 2 * REFERENCE_RATE,
                    vy=float(state[5] + state[7]) / 2 * REFERENCE_RATE,
                )
            )
        return people
