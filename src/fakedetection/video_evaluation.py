"""Aggregate window predictions into one majority vote per source video."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class VideoPrediction:
    video: str
    label: int
    mean_logit: float
    window_count: int


class VideoVoteAccumulator:
    """Track window votes for each source video."""

    def __init__(self):
        self.groups = {}

    def add(self, video, label, logit):
        if label not in (0, 1) or not math.isfinite(logit):
            raise ValueError(f"Invalid prediction for video {video!r}")

        if video not in self.groups:
            self.groups[video] = [label, 0, 0.0]
        group = self.groups[video]

        if group[0] != label:
            raise ValueError(f"Inconsistent labels for video {video!r}")

        group[1] += 1
        group[2] += logit

    def predictions(self):
        results = []
        for video, (label, count, logit_sum) in self.groups.items():
            mean_logit = logit_sum / count
            results.append(VideoPrediction(video, label, mean_logit, count))

        if not results:
            raise ValueError("The test dataset is empty")
        return results