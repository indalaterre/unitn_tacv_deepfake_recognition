"""Aggregate window predictions into one majority vote per source video."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class VideoPrediction:
    video: str
    label: int
    prediction: int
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
            self.groups[video] = [label, 0, 0, 0.0]
        group = self.groups[video]
        if group[0] != label:
            raise ValueError(f"Inconsistent labels for video {video!r}")
        group[1] += 1
        group[2] += int(logit > 0)
        group[3] += logit

    def predictions(self):
        results = []
        for video, (label, count, positive_votes, logit_sum) in self.groups.items():
            mean_logit = logit_sum / count
            if 2 * positive_votes == count:
                prediction = int(mean_logit > 0)
            else:
                prediction = int(2 * positive_votes > count)
            results.append(VideoPrediction(video, label, prediction, mean_logit, count))

        if not results:
            raise ValueError("The test dataset is empty")
        return results


def aggregate_video_predictions(windows):
    """Aggregate (video, label, logit) tuples by majority vote.

    A logit above zero votes for class 1. Ties use the mean logit,
    with an exact zero assigned to class 0.
    """
    accumulator = VideoVoteAccumulator()
    for window in windows:
        accumulator.add(*window)
    return accumulator.predictions()
