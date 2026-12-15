import os
import cv2
import kagglehub
import torch
import pathlib
import numpy as np
import torch.utils.data as data

from dataclasses import dataclass

from torchvision.transforms import v2

from contextlib import contextmanager, ExitStack

from fakedetection.wavelets import apply_haar_bands_swap

PYRAMID_FLOW_GENERATOR = "pyramid_h264"

REAL_FOLDER = 'real_panda'
FAKE_FOLDER = 'pyramidflow_test'

FAKE_LABEL = 0
REAL_LABEL = 1


@dataclass(frozen=True)
class VideoAsset:
    member: str
    generator: str
    label: int

    window_index: int
    sequency_start: int


class PyramidFlowTestDataset(data.Dataset):

    def __init__(self,
                 assets_dir,
                 dilatation=1,
                 subset_indices=None,
                 window_frames=16,
                 sub_percentage=1,
                 wavelet_replacement=False):

        self.assets_dir = assets_dir
        self.dilatation = dilatation
        self.window_frames = window_frames
        self.wavelet_replacement = wavelet_replacement
        self.batch_span = int(self.window_frames - 1) * self.dilatation + 1

        self.samples = []

        self.assets_dir = pathlib.Path(assets_dir).resolve()
        if not self.assets_dir.is_dir():
            raise FileNotFoundError(f"{assets_dir} is not a directory")

        self.real_folder = self.assets_dir / REAL_FOLDER
        self.fake_folder = self.assets_dir / FAKE_FOLDER

        self.add_samples_folder(self.real_folder, "real_panda", REAL_LABEL)
        self.add_samples_folder(self.fake_folder, PYRAMID_FLOW_GENERATOR, FAKE_LABEL)

        self.subset_indices = subset_indices
        if subset_indices is None:
            self.subset_indices = self.cut_dataset(sub_percentage)
        else:
            self.samples = [self.samples[i] for i in subset_indices]

        self.base_transform = self._get_image_base_transform()
        self.transform = self._get_image_transform()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        is_fake = sample.label == FAKE_LABEL

        path = self._extract_path(sample)
        clip = self._read_video(path=path,
                                is_fake=is_fake,
                                sequence_start=sample.sequency_start)

        return {
            "clip": clip,
            "label": sample.label,
            "video": sample.member,
        }

    def get_subset_indices(self):
        return self.subset_indices

    def get_splitting_metadata(self):
        labels = []
        sources = []

        for sample in self.samples:
            labels.append(sample.label)
            sources.append(pathlib.Path(sample.member).stem)

        return labels, sources

    def cut_dataset(self, percentage):
        assert 0 < percentage <= 1, "The percentage should be between 0 and 1"

        original_samples = self.samples
        original_size = len(original_samples)

        if percentage == 1:
            selected_indices = np.arange(original_size)
        else:
            new_size = int(original_size * percentage)
            print(
                f"Cutting the dataset with percentage {percentage:.0%}... "
                f"From {original_size} to {new_size}"
            )
            selected_indices = np.random.choice(original_size, size=new_size, replace=False)
            self.samples = [original_samples[i] for i in selected_indices]

        return selected_indices

    def add_samples_folder(self, folder_name, generator, label):
        folder_path = pathlib.Path(os.path.join(self.assets_dir, folder_name))
        if not folder_path.is_dir():
            raise FileNotFoundError(f"{folder_name} is not a directory")

        videos = sorted(video for video in folder_path.glob("*.mp4") if video.is_file())
        if not videos or len(videos) == 0:
            raise ValueError(f"No MP4 test videos found in {folder_path}")

        for video in videos:
            member = str(video.relative_to(self.assets_dir))

            with ExitStack() as stack:
                cap = stack.enter_context(self._open_video(video))

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                if total_frames < 1 or total_frames < self.batch_span:
                    continue

                batch_starts = np.linspace(0, total_frames - self.batch_span, self.batch_span, dtype=int)
                for window_index, start in enumerate(batch_starts):
                    self.samples.append(VideoAsset(member, generator, label, window_index, start))

    def _read_video(self, path, sequence_start, is_fake=False):
        with ExitStack() as stack:
            cap = stack.enter_context(self._open_video(path))

            clip = self._read_clip(cap, path, sequence_start, self.batch_span)
            clip, crop_params = self._crop_clip(clip)

            if self.wavelet_replacement and is_fake:
                donor_path = self.real_folder / pathlib.Path(path.relative_to(self.fake_folder))
                if donor_path.is_file():
                    donor_capture = stack.enter_context(self._open_video(donor_path))
                    donor_clip = self._read_clip(donor_capture, path, sequence_start, self.batch_span)
                    donor_clip, _ = self._crop_clip(donor_clip, crop_params)

                    clip = self.transform(clip, self.base_transform(donor_clip))
                else:
                    clip = self.transform(clip)
            else:
                clip = self.transform(clip)

            return clip.permute(1, 0, 2, 3)

    def _read_clip(self, cap, path, start, batch_span):
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(start)):
            raise RuntimeError(f"Couldn't seek for frame {start} in {path}")

        frames = []
        for offset in range(batch_span):
            success, frame = cap.read()
            if not success or frame is None:
                raise RuntimeError(f"Couldn't read frame {start} in {path}")

            if offset % self.dilatation == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(torch.from_numpy(rgb).permute(2, 0, 1))

        return torch.stack(frames, dim=0)

    @staticmethod
    def _get_image_base_transform():
        return v2.Compose([
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize((224, 224)),
        ])

    def _get_image_transform(self):
        prepare = self._get_image_base_transform()

        normalize = v2.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        )

        if self.wavelet_replacement:
            return self.haar_replacement_transform(prepare, normalize)
        else:
            return v2.Compose([prepare, normalize])

    def _get_crop_params(self):
        return None, None, None

    @staticmethod
    def haar_replacement_transform(pre_transform, post_transform):
        def apply_transform(fake, real_donor=None):
            fake_clip = pre_transform(fake)
            if real_donor is None:
                return post_transform(fake_clip)

            real_clip = pre_transform(real_donor)
            fake_clip, base_swap, axis_swap = apply_haar_bands_swap(fake_clip, real_clip)

            return post_transform(fake_clip)

        return apply_transform

    def _crop_clip(self, clip, crop_params=None):
        height, width = clip.shape[-2:]

        if crop_params is None:
            crop_params = self._get_crop_params()

        size, top, left = crop_params
        if size is None:
            return clip, (None, None, None)

        crop_height = max(1, round(height * size))
        crop_width = max(1, round(width * size))

        y = round((height - crop_height) * top)
        x = round((width - crop_width) * left)

        return clip[..., y:y + crop_height, x:x + crop_width], (size, top, left)

    def _extract_path(self, sample):
        return self.assets_dir / sample.member

    @staticmethod
    @contextmanager
    def _open_video(path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(f"{path} is not a video")
        yield cap

        cap.release()


class CenterCropPyramidFlowDataset(PyramidFlowTestDataset):

    def __init__(self,
                 assets_dir,
                 dilatation=1,
                 subset_indices=None,
                 window_frames=16,
                 sub_percentage=1,
                 center_scale=0.8,
                 wavelet_replacement=False):
        super().__init__(assets_dir=assets_dir,
                         dilatation=dilatation,
                         window_frames=window_frames,
                         sub_percentage=sub_percentage,
                         subset_indices=subset_indices,
                         wavelet_replacement=wavelet_replacement)

        self.center_scale = center_scale

    def _get_crop_params(self):
        if not 0 < self.center_scale <= 1:
            raise ValueError("center_scale must be in (0, 1]")
        size = self.center_scale
        top = left = 0.5

        return size, top, left


class RandomCropPyramidFlowDataset(PyramidFlowTestDataset):

    def _get_crop_params(self):
        random_size, top, left = torch.rand(3).tolist()
        size = 0.8 + 0.2 * random_size

        return size, top, left


class CalebDFTestDataset(PyramidFlowTestDataset):
    DATASET_HANDLE = "reubensuju/celeb-df-v2"

    VIDEO_LABELS = {
        "celeb-real": REAL_LABEL,
        "youtube-real": REAL_LABEL,
        "celeb-synthesis": FAKE_LABEL,
    }

    def __init__(self,
                 assets_dir="assets/test",
                 dilatation=1,
                 window_frames=16,
                 sub_percentage=1,
                 subset_indices=None,
                 center_scale=0.8, ):

        target_dir = pathlib.Path(assets_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        downloaded_path = kagglehub.dataset_download(self.DATASET_HANDLE, output_dir=str(target_dir))

        self.assets_dir = pathlib.Path(downloaded_path).resolve()
        self.dilatation = dilatation
        self.window_frames = window_frames
        self.center_scale = center_scale
        self.wavelet_replacement = False
        self.batch_span = int(self.window_frames - 1) * self.dilatation + 1

        if self.dilatation < 1:
            raise ValueError("dilatation must be at least 1")
        if self.window_frames < 1:
            raise ValueError("window_frames must be at least 1")
        if not 0 < self.center_scale <= 1:
            raise ValueError("center_scale must be in (0, 1]")

        self.samples = []

        for video in sorted(self.assets_dir.rglob("*.mp4")):
            relative_path = video.relative_to(self.assets_dir)
            category = next(
                (
                    part
                    for part in relative_path.parts[:-1]
                    if part.lower() in self.VIDEO_LABELS
                ),
                None,
            )
            if category is None:
                continue

            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                cap.release()
                raise FileNotFoundError(f"{video} is not a readable video")

            try:
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                cap.release()

            if total_frames < self.batch_span:
                continue

            label = self.VIDEO_LABELS[category.lower()]
            starts = np.linspace(
                0,
                total_frames - self.batch_span,
                num=self.batch_span,
                dtype=int,
            )

            for window_index, start in enumerate(starts):
                self.samples.append(
                    VideoAsset(
                        member=str(relative_path),
                        generator=category,
                        label=label,
                        window_index=window_index,
                        sequency_start=int(start),
                    )
                )

        if not self.samples:
            expected = ", ".join(self.VIDEO_LABELS)
            raise ValueError(
                f"No usable MP4 videos found under {self.assets_dir}. "
                f"Expected videos in folders: {expected}"
            )

        self.subset_indices = subset_indices
        if subset_indices is None:
            self.subset_indices = self.cut_dataset(sub_percentage)
        else:
            self.samples = [self.samples[i] for i in subset_indices]

        self.base_transform = self._get_image_base_transform()
        self.transform = self._get_image_transform()

    def _get_crop_params(self):
        return self.center_scale, 0.5, 0.5
