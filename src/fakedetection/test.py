import torch
import mlflow
import torch.nn as nn
from torch.utils.data import DataLoader

from fakedetection.datasets import CalebDFTestDataset
from fakedetection.models import load_detector
from fakedetection.tracking import log_test_statistics
from fakedetection.train import run_validation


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

    mlflow.log_params({
        "source_backbone": checkpoint["backbone_name"],
        "source_best_epoch": int(checkpoint["best_epoch"]),
        "test_aggregation": "mean_logits_per_video",
        "test_video_count": len(dataset),
    })

    backbone, classification_model = load_detector(backbone_name=checkpoint['backbone_name'], device=device)

    classification_model.load_state_dict(checkpoint['model_head'], strict=True)
    classification_model.to(device=device)

    backbone.eval()
    classification_model.eval()

    test_loss, f1_score = run_validation(backbone, classification_model, dataloader, nn.BCEWithLogitsLoss(), device)

    log_test_statistics(statistics={'loss': test_loss, 'f1_score': f1_score})
