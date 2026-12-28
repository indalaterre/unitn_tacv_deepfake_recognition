"""Lightweight file-based experiment tracking for FakeDetection.

Each experiment stores JSON metadata and JSONL metrics under the configured
tracking directory. Model checkpoints are stored both with the run's artifacts
and in the configured checkpoint directory.
"""

import hashlib
import json
import math
import re
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

from omegaconf import OmegaConf

from fakedetection.checkpoints import save_checkpoint
from fakedetection.wavelets import HAAR_SWAP_PROBABILITY

_tracking_root = Path("outputs/tracking").resolve()
_active_experiment_id = None
_active_run = None


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    name: str


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    experiment_id: str


@dataclass
class Run:
    info: RunInfo
    name: str
    path: Path


def _now():
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        json.dump(_jsonable(value), temporary, indent=2, sort_keys=True)
        temporary.write("\n")
        temporary.flush()
        temp_path = Path(temporary.name)
    temp_path.replace(path)


def _read_json(path, default=None):
    try:
        with path.open(encoding="utf-8") as source:
            return json.load(source)
    except FileNotFoundError:
        return default


def _experiment_dir(experiment_id):
    return _tracking_root / "experiments" / str(experiment_id)


def _run_metadata(run):
    return _read_json(run.path / "run.json", {})


def _save_run_metadata(run, metadata):
    _write_json(run.path / "run.json", metadata)


def _require_active_run():
    if _active_run is None:
        raise RuntimeError("No active file-tracking run; use start_run() first")
    return _active_run


def _record_metrics(metrics, step=None):
    run = _require_active_run()
    values = {str(name): _jsonable(value) for name, value in metrics.items()}
    event = {"timestamp": _now(), "step": step, "metrics": values}

    metrics_path = run.path / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(event, sort_keys=True) + "\n")
        output.flush()

    metadata = _run_metadata(run)
    metadata.setdefault("metrics", {}).update(values)
    _save_run_metadata(run, metadata)


def set_tracking_directory(directory):
    """Set the root directory for file-based tracking.

    Accepts a plain path or a ``file:///absolute/path`` URI. HTTP and SQLite
    URIs are rejected to avoid silently writing to an unexpected location.
    """
    global _tracking_root

    value = str(directory)
    if value.startswith("file://"):
        value = unquote(value[len("file://"):])
    elif "://" in value:
        raise ValueError(
            "File tracking expects a directory path or file:// URI, "
            f"not {value!r}"
        )

    _tracking_root = Path(value).expanduser().resolve()
    _tracking_root.mkdir(parents=True, exist_ok=True)


def set_experiment(experiment_name):
    """Select or create an experiment directory, stable across invocations."""
    global _active_experiment_id

    name = str(experiment_name)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._") or "experiment"
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    experiment_id = f"{slug[:64]}-{digest}"
    directory = _experiment_dir(experiment_id)
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "experiment.json", {
        "experiment_id": experiment_id,
        "name": name,
    })
    _active_experiment_id = experiment_id
    return Experiment(experiment_id=experiment_id, name=name)


@contextmanager
def start_run(experiment_id=None, run_name=None, tags=None):
    """Start a run context and persist its final status on exit."""
    global _active_run

    if _active_run is not None:
        raise RuntimeError("Nested file-tracking runs are not supported")

    selected_experiment_id = experiment_id or _active_experiment_id
    if selected_experiment_id is None:
        raise RuntimeError("Call set_experiment() before start_run()")

    run_id = uuid.uuid4().hex
    run_name = str(run_name or run_id)
    run_path = _experiment_dir(selected_experiment_id) / "runs" / run_id
    run_path.mkdir(parents=True, exist_ok=False)
    run = Run(
        info=RunInfo(run_id=run_id, experiment_id=str(selected_experiment_id)),
        name=run_name,
        path=run_path,
    )
    metadata = {
        "run_id": run_id,
        "experiment_id": str(selected_experiment_id),
        "run_name": run_name,
        "status": "RUNNING",
        "started_at": _now(),
        "ended_at": None,
        "tags": _jsonable(tags or {}),
        "params": {},
        "metrics": {},
    }
    _save_run_metadata(run, metadata)
    _write_json(run.path / "tags.json", metadata["tags"])
    _active_run = run

    try:
        yield run
    except BaseException as error:
        metadata = _run_metadata(run)
        metadata.update({
            "status": "FAILED",
            "ended_at": _now(),
            "error": f"{type(error).__name__}: {error}",
        })
        _save_run_metadata(run, metadata)
        raise
    else:
        metadata = _run_metadata(run)
        metadata.update({"status": "FINISHED", "ended_at": _now()})
        _save_run_metadata(run, metadata)
    finally:
        _active_run = None


def set_tag(key, value):
    run = _require_active_run()
    metadata = _run_metadata(run)
    metadata.setdefault("tags", {})[str(key)] = _jsonable(value)
    _save_run_metadata(run, metadata)
    _write_json(run.path / "tags.json", metadata["tags"])


def log_params(params):
    run = _require_active_run()
    metadata = _run_metadata(run)
    metadata.setdefault("params", {}).update(_jsonable(params))
    _save_run_metadata(run, metadata)
    _write_json(run.path / "params.json", metadata["params"])


def log_metrics(metrics, step=None):
    _record_metrics(metrics, step=step)


def log_metric(name, value, step=None):
    _record_metrics({name: value}, step=step)


def log_artifact(local_path, artifact_path=None):
    run = _require_active_run()
    source = Path(local_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Artifact is not a file: {source}")

    destination_dir = run.path / "artifacts"
    if artifact_path:
        destination_dir /= Path(artifact_path)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / source.name
    if source != destination.resolve():
        shutil.copy2(source, destination)
    return destination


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

    serialized = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def find_cached_checkpoints(experiment_id, cache_key):
    runs_dir = _experiment_dir(experiment_id) / "runs"
    candidates = []
    if not runs_dir.is_dir():
        return None

    for run_dir in runs_dir.iterdir():
        metadata = _read_json(run_dir / "run.json", {})
        checkpoint = run_dir / "artifacts" / "checkpoints" / "best_head.pt"
        if (
                metadata.get("status") == "FINISHED"
                and metadata.get("tags", {}).get("cache_key") == cache_key
                and metadata.get("tags", {}).get("checkpoint_logged") == "true"
                and checkpoint.is_file()
        ):
            candidates.append((metadata.get("ended_at", ""), checkpoint))

    if not candidates:
        return None
    return str(max(candidates, key=lambda item: item[0])[1])


def find_best_model_by_val_loss(experiment_id,
                                backbone_name=None,
                                haar_enabled=None,
                                gelu_enabled=None):
    runs_dir = _experiment_dir(experiment_id) / "runs"
    candidates = []
    if runs_dir.is_dir():
        for run_dir in runs_dir.iterdir():
            metadata = _read_json(run_dir / "run.json", {})
            params = metadata.get("params", {})
            if backbone_name is not None and params.get("backbone_name") != backbone_name:
                continue
            if haar_enabled is not None:
                recorded_haar = params.get("augmentation_haar_enabled", params.get("dataset.wavelet_swap"))
                if str(recorded_haar).lower() != str(haar_enabled).lower():
                    continue

            if gelu_enabled is not None:
                recorded_gelu = params.get("score_gelu_enabled")
                if recorded_gelu != str(gelu_enabled).lower():
                    continue
            checkpoint = run_dir / "artifacts" / "checkpoints" / "best_head.pt"
            metric = metadata.get("metrics", {}).get("best_validation_loss")
            if (
                    metadata.get("status") == "FINISHED"
                    and metadata.get("tags", {}).get("checkpoint_logged") == "true"
                    and checkpoint.is_file()
                    and isinstance(metric, (int, float))
                    and math.isfinite(metric)
            ):
                candidates.append((metric, str(run_dir.name), checkpoint))

    if not candidates:
        raise ValueError(
            f"No completed checkpoint for backbone={backbone_name!r}, "
            f"haar={haar_enabled!r}, gelu={gelu_enabled!r}"
        )

    _, run_id, checkpoint = min(candidates, key=lambda item: (item[0], item[1]))
    return str(checkpoint), run_id


def log_epoch_details(epoch_number, seconds, val_seconds):
    log_metrics({
        "epoch/seconds": int(seconds),
        "epoch/val_seconds": int(val_seconds),
    }, step=epoch_number)


def log_training_statistics(epoch_number: int, statistics: Mapping[str, int | float]) -> None:
    log_metrics(
        {f"training/{name}": value for name, value in statistics.items()},
        step=epoch_number,
    )


def log_test_statistics(statistics: Mapping[str, int | float]) -> None:
    log_metrics({f"test/{name}": value for name, value in statistics.items()})


def log_haar_augmentation(enabled, probability=HAAR_SWAP_PROBABILITY):
    if not 0 <= probability <= 1:
        raise ValueError("Haar swap probability must be between 0 and 1")

    log_params({
        "augmentation_haar_enabled": str(enabled).lower(),
        "augmentation_haar_baseband_probability": probability,
        "augmentation_haar_axis_probability": probability,
        "augmentation_haar_any_swap_probability": (
            1 - (1 - probability) ** 2 if enabled else 0.0
        ),
    })


def log_haar_statistics(statistics, dataset_length, epoch_number):
    if dataset_length <= 0:
        raise ValueError("dataset_length must be greater than zero")

    log_metrics({
        "augmentation/haar/base_swap_rate": statistics["base_swaps"] / dataset_length,
        "augmentation/haar/axis_swap_rate": statistics["axis_swaps"] / dataset_length,
    }, step=epoch_number)


def train_with_tracking(cache_key, config, train_hyperparams, dataset_params, train_fn):
    run_name = (
        f"{config.backbone_name}-"
        f"haar-{str(config.dataset.preprocessing.wavelet_swap).lower()}"
    )
    with start_run(run_name=run_name, tags={"cache_key": cache_key}) as run:
        config_snapshot = OmegaConf.to_container(config, resolve=True)
        _write_json(run.path / "configuration.json", config_snapshot)
        log_params({
            **dict(train_hyperparams),
            "backbone_name": config.backbone_name,
            "seed": config.seed,
            **{f"dataset.{key}": value for key, value in dataset_params.items()},
        })
        log_haar_augmentation(enabled=config.dataset.preprocessing.wavelet_swap)
        log_params({
            "score_gelu_enabled": str(config.training.score.use_gelu).lower()
        })

        results = train_fn(
            config=config,
            dataset_params=dataset_params,
            train_hyperparams=train_hyperparams,
        )

        checkpoint_path = (
                Path(config.tracking.checkpoint_path) / run.info.run_id / "best_head.pt"
        )
        checksum = save_checkpoint({
            **results,
            "cache_key": cache_key,
            "backbone_name": config.backbone_name,
        }, checkpoint_path)

        log_artifact(checkpoint_path, artifact_path="checkpoints")
        log_artifact(str(checkpoint_path) + ".sha256", artifact_path="checkpoints")
        set_tag("checkpoint_sha256", checksum)
        set_tag("checkpoint_logged", "true")
        return results
