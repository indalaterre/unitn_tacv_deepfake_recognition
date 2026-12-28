import unittest
import numpy as np

from unittest.mock import patch
from dataclasses import dataclass

from fakedetection.train import split_dataset

@dataclass(frozen=True)
class WindowSample:
    label: int
    source_video: str


class SyntheticWindowDataset:
    def __init__(self):
        self.samples = [
            WindowSample(label, f"source-{video_index}.mp4")
            for label in (0, 1)
            for video_index in range(10)
            for _ in range(3)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        return None, sample.label, sample.source_video

    def get_splitting_metadata(self):
        labels = [sample.label for sample in self.samples]
        source_videos = [sample.source_video for sample in self.samples]
        return labels, source_videos

    def get_subset_indices(self):
        return np.arange(len(self.samples))


class SplitDatasetTests(unittest.TestCase):
    def setUp(self):
        self.dataset = SyntheticWindowDataset()

        params = {
            "workers": 0,
            "folder_path": "unused-by-mock",
            "subset_percentage": 1.0,
            "wavelet_swap": False,
        }

        with (
            patch(
                "fakedetection.train.RandomCropPyramidFlowDataset",
                return_value=self.dataset,
            ),
            patch(
                "fakedetection.train.CenterCropPyramidFlowDataset",
                return_value=self.dataset,
            ),
        ):
            self.train_loader, self.val_loader = split_dataset(
                device="cpu",
                dataset_params=params,
                batch_size=4,
                val_batch_size=4,
                val_size=0.2,
            )

    def test_source_videos_do_not_cross_splits(self):
        train_indices = self.train_loader.dataset.indices
        val_indices = self.val_loader.dataset.indices
        _, source_videos = self.dataset.get_splitting_metadata()

        train_videos = {source_videos[index] for index in train_indices}
        val_videos = {source_videos[index] for index in val_indices}

        self.assertTrue(train_videos.isdisjoint(val_videos))
        self.assertEqual(
            set(train_indices) | set(val_indices),
            set(range(len(self.dataset))),
        )

    def test_validation_retains_both_classes_and_balanced_ratio(self):
        val_indices = self.val_loader.dataset.indices
        labels, _ = self.dataset.get_splitting_metadata()
        val_labels = [labels[index] for index in val_indices]

        self.assertEqual(set(val_labels), {0, 1})
        self.assertAlmostEqual(
            sum(val_labels) / len(val_labels),
            sum(labels) / len(labels),
            delta=0.05,
        )


if __name__ == "__main__":
    unittest.main()
