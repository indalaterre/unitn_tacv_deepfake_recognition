import time

import torch
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from fakedetection.datasets import GenBusterTestDataset
from fakedetection.models import load_detector
from fakedetection.tracking.tracking_backend import log_params, log_test_statistics
from fakedetection.tracking.video_data import VideoDataTracking
from fakedetection.train import calculate_hardware_info, feed_batch_in_model
from fakedetection.video_evaluation import VideoVoteAccumulator


@torch.inference_mode()
def run_video_evaluation(backbone, head, loader, device):
    head.eval()
    gpu_stats = {}
    next_sample = 0.0
    use_cuda = torch.device(device).type == "cuda"

    video_tracker = VideoDataTracking()
    accumulator = VideoVoteAccumulator()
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

            video_tracker.update(video_ids=batch['video'],
                                 labels=batch['label'],
                                 logits=logits)

            if time.monotonic() >= next_sample:
                if use_cuda:
                    gpu_stats["GPU"], gpu_stats["VRAM_peak"] = calculate_hardware_info(device)
                stats = video_statistics(accumulator.predictions())
                progress.set_postfix(
                    video_loss=f"{stats['loss']:.4g}",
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

    return statistics, video_tracker


def video_statistics(videos):
    labels = [video.label for video in videos]
    mean_logits = [video.mean_logit for video in videos]
    predictions = [int(logits > 0) for logits in mean_logits]

    logits_tensor = torch.tensor(mean_logits, dtype=torch.float64)
    labels_tensor = torch.tensor(labels, dtype=torch.float64)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(input=logits_tensor,
                                                                target=labels_tensor)

    f1_real = f1_score(labels, predictions, pos_label=1, zero_division=0)
    return {
        "loss": loss.item(),
        "accuracy": accuracy_score(labels, predictions),
        # Balanced accuracy needs both ground-truth classes to be meaningful.
        # During streaming evaluation the dataset may begin with one class.
        "balanced_accuracy": (
            balanced_accuracy_score(labels, predictions)
            if len(set(labels)) == 2 else None
        ),
        "f1_score": f1_real,
        "f1_real": f1_real,
        "f1_fake": f1_score(labels, predictions, pos_label=0, zero_division=0),
    }


def test_with_tracking(config,
                       best_model_path,
                       prediction_path,
                       source_run_id):
    device = config.device
    n_workers = config.test.workers
    batch_size = config.test.batch_size

    checkpoint = torch.load(best_model_path, map_location='cpu', weights_only=True)

    dataset = GenBusterTestDataset(assets_dir=config.dataset.path)
    dataloader = DataLoader(dataset,
                            shuffle=False,
                            batch_size=batch_size,
                            num_workers=n_workers,
                            pin_memory=device != 'cpu')

    use_gelu = bool(checkpoint.get("use_gelu", False))
    backbone, classification_model = load_detector(backbone_name=checkpoint['backbone_name'],
                                                   device=device,
                                                   use_gelu=use_gelu)

    classification_model.load_state_dict(checkpoint['model_head'], strict=True)
    classification_model.to(device=device)

    backbone.eval()
    classification_model.eval()

    statistics, video_tracker = run_video_evaluation(backbone, classification_model, dataloader, device)
    log_params({
        "source_backbone": checkpoint["backbone_name"],
        "source_best_epoch": int(checkpoint["best_epoch"]),
        "source_use_gelu": use_gelu,
        "test_aggregation": "mean_logit_per_video",
        "test_loss_aggregation": "bce_on_mean_logit_per_video"
    })

    video_tracker.save(output_path=prediction_path,
                       model_name=checkpoint["backbone_name"],
                       checkpoint_id=source_run_id)

    log_test_statistics(statistics=statistics)
    return statistics
