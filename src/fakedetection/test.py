import time

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from fakedetection.datasets import CalebDFTestDataset
from fakedetection.models import load_detector
from fakedetection.tracking_backend import log_params, log_test_statistics
from fakedetection.train import calculate_hardware_info, feed_batch_in_model
from fakedetection.video_evaluation import VideoVoteAccumulator


@torch.inference_mode()
def run_video_evaluation(backbone, head, loader, device):
    head.eval()
    accumulator = VideoVoteAccumulator()
    gpu_stats = {}
    next_sample = 0.0
    use_cuda = torch.device(device).type == "cuda"

    with tqdm(total=len(loader), desc="Testing", unit="batch", dynamic_ncols=True) as progress:
        for batch in loader:
            logits = feed_batch_in_model(backbone, head, batch, device)
            for window in zip(
                batch["video"],
                batch["label"].long().tolist(),
                logits.float().cpu().tolist(),
                strict=True,
            ):
                accumulator.add(*window)

            if time.monotonic() >= next_sample:
                if use_cuda:
                    gpu_stats["GPU"], gpu_stats["VRAM_peak"] = calculate_hardware_info(device)
                stats = video_statistics(accumulator.predictions())
                progress.set_postfix(
                    loss=f"{stats['loss']:.4g}",
                    f1_score=f"{stats['f1_score']:.4g}",
                    **gpu_stats,
                    refresh=False,
                )
                next_sample = time.monotonic() + 2.0
            progress.update()

        statistics = video_statistics(accumulator.predictions())
        progress.set_postfix(
            loss=f"{statistics['loss']:.4g}",
            f1_score=f"{statistics['f1_score']:.4g}",
            **gpu_stats,
        )

    return statistics


def video_statistics(videos):
    labels = [video.label for video in videos]
    predictions = [video.prediction for video in videos]
    # Compute one loss per video using its mean logit.
    loss = nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([video.mean_logit for video in videos], dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32),
    ).item()

    return {
        "loss": loss,
        "f1_score": f1_score(labels, predictions, pos_label=1, zero_division=0),
        "video_count": len(videos),
        "window_count": sum(video.window_count for video in videos),
    }


def test_with_tracking(config, best_model_path):
    device = config.device
    n_workers = config.test.workers
    batch_size = config.test.batch_size

    checkpoint = torch.load(best_model_path, map_location='cpu', weights_only=True)

    dataset = CalebDFTestDataset()
    dataloader = DataLoader(dataset,
                            batch_size=batch_size,
                            num_workers=n_workers,
                            pin_memory=device != 'cpu')

    backbone, classification_model = load_detector(backbone_name=checkpoint['backbone_name'], device=device)

    classification_model.load_state_dict(checkpoint['model_head'], strict=True)
    classification_model.to(device=device)

    backbone.eval()
    classification_model.eval()

    statistics = run_video_evaluation(backbone, classification_model, dataloader, device)
    log_params({
        "source_backbone": checkpoint["backbone_name"],
        "source_best_epoch": int(checkpoint["best_epoch"]),
        "test_aggregation": "majority_vote_per_video",
        "test_tie_break": "mean_logit_above_zero",
        "test_loss_aggregation": "bce_on_mean_logit_per_video",
        "test_video_count": statistics.pop("video_count"),
        "test_window_count": statistics.pop("window_count"),
    })

    log_test_statistics(statistics=statistics)
