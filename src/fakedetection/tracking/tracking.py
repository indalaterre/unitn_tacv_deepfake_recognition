import hashlib
import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import mlflow
import torch
from mlflow import MlflowClient

from fakedetection.checkpoints import save_checkpoint
from fakedetection.wavelets import HAAR_SWAP_PROBABILITY

_tracking_uri = None

def set_tracking_uri(uri):
    global _tracking_uri

    _tracking_uri = uri
    mlflow.set_tracking_uri(uri)

def set_experiment(experiment_name):
    return mlflow.set_experiment(experiment_name)

def start_run(*args, **kwargs):
    return mlflow.start_run(*args, **kwargs)

def set_tag(key, value):
    mlflow.set_tag(key, value)

def log_params(params):
    mlflow.log_params(params)

@lru_cache(maxsize=None)
def get_client():
    return MlflowClient(_tracking_uri)

def build_cache_key(config):
    assets = Path(config.dataset.path).resolve()
    manifest = [
        (
            str(path.relative_to(assets)),
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in sorted(assets.rglob("*.mp4"))
    ]

    payload = {
        "backbone": config.backbone_name,
        "seed": config.seed,
        "training": {
            "lr": config.training.lr,
            "epochs": config.training.epochs,
            "patience": config.training.patience,
            "batch_size": config.training.batch_size,
            "use_gelu": bool(config.training.score.use_gelu)
        },
        "dataset": {
            "subset_percentage": config.dataset.subset.percentage,
            "manifest": manifest,
            "wavelet_swap": config.dataset.preprocessing.wavelet_swap
        },
        "preprocessing": dict(config.dataset.preprocessing),
    }

    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()

def find_cached_checkpoints(experiment_id, cache_key):
    client = get_client()

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"tags.cache_key= '{cache_key}'"
            "AND tags.checkpoint_logged = 'true'"
            "AND attributes.status = 'FINISHED'"
        ),
        order_by=["attributes.end_time DESC"],
        max_results=1
    )

    if not runs:
        return None

    run_id = runs[0].info.run_id
    return mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs/{run_id}/checkpoints/best_head.pt",
        tracking_uri=_tracking_uri,
    )

def find_best_model_by_val_loss(experiment_id,
                                backbone_name=None,
                                haar_enabled=None,
                                gelu_enabled=None):
    client = get_client()

    page_token = None
    while True:
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=(
                "attributes.status = 'FINISHED' "
                "AND tags.checkpoint_logged = 'true' "
                "AND metrics.best_validation_loss >= 0"
            ),
            order_by=["metrics.best_validation_loss ASC"],
            max_results=1000,
            page_token=page_token,
        )
        for run in runs:
            params = run.data.params
            if haar_enabled is not None and params.get("augmentation_haar_enabled") != str(haar_enabled).lower():
                continue
            if gelu_enabled is not None and params.get("score_gelu_enabled") != str(gelu_enabled).lower():
                    continue

            recorded_backbone = params.get("backbone_name")
            if backbone_name is not None and recorded_backbone is not None and recorded_backbone != backbone_name:
                continue
            run_id = run.info.run_id
            path = mlflow.artifacts.download_artifacts(
                artifact_uri=f"runs/{run_id}/checkpoints/best_head.pt",
                tracking_uri=_tracking_uri,
            )
            # Older MLflow runs may only record the backbone in the checkpoint.
            if backbone_name is not None and recorded_backbone is None:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                if checkpoint.get("backbone_name") != backbone_name:
                    continue
            return path, run_id
        page_token = runs.token
        if not page_token:
            break
    raise ValueError(
        f"No completed checkpoint in {experiment_id} for "
        f"backbone={backbone_name!r}, haar={haar_enabled!r}"
    )


def log_epoch_details(epoch_number, seconds, val_seconds):
    mlflow.log_metrics(
        {
            "epoch/seconds": int(seconds),
            "epoch/val_seconds": int(val_seconds),
        },
        step=epoch_number,
    )


def log_training_statistics(
        epoch_number: int,
        statistics: Mapping[str, int | float],
) -> None:
    mlflow.log_metrics(
        {f"training/{name}": value for name, value in statistics.items()},
        step=epoch_number,
    )

def log_test_statistics(statistics: Mapping[str, int | float]) -> None:
    mlflow.log_metrics({f"test/{name}": value for name, value in statistics.items()})


def log_metric(name, value):
    mlflow.log_metric(name, value)


def log_haar_augmentation(enabled, probability=HAAR_SWAP_PROBABILITY):
    if not 0 <= probability <= 1:
        raise ValueError("Haar swap probability must be between 0 and 1")

    mlflow.log_params(
        {
            "augmentation_haar_enabled": str(enabled).lower(),
            "augmentation_haar_baseband_probability": probability,
            "augmentation_haar_axis_probability": probability,
            "augmentation_haar_any_swap_probability": (
                1 - (1 - probability) ** 2 if enabled else 0.0
            ),
        }
    )

def log_haar_statistics(statistics, dataset_length, epoch_number):
    if dataset_length <= 0:
        raise ValueError("dataset_length must be greater than zero")

    mlflow.log_metrics(
        {
            "augmentation/haar/base_swap_rate": (
                statistics["base_swaps"] / dataset_length
            ),
            "augmentation/haar/axis_swap_rate": (
                statistics["axis_swaps"] / dataset_length
            ),
        },
        step=epoch_number,
    )


def train_with_tracking(cache_key, config, train_hyperparams, dataset_params, train_fn):
    with mlflow.start_run(tags={'cache_key': cache_key}) as run:
        mlflow.log_param("backbone_name", config.backbone_name)
        mlflow.log_param(
            'score_gelu_enabled',
            str(config.training.score.use_gelu).lower()
        )
        log_haar_augmentation(enabled=config.dataset.preprocessing.wavelet_swap)

        results = train_fn(config=config,
                           dataset_params=dataset_params,
                           train_hyperparams=train_hyperparams)

        checkpoint_path = Path(config.tracking.checkpoint_path) / run.info.run_id / 'best_head.pt'
        checksum = save_checkpoint({
            **results,
            'cache_key': cache_key,
            'backbone_name': config.backbone_name,
        }, checkpoint_path)

        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")
        mlflow.log_artifact(str(checkpoint_path) + ".sha256", artifact_path="checkpoints")
        mlflow.set_tag("checkpoint_sha256", checksum)
        mlflow.set_tag('checkpoint_logged', 'true')
