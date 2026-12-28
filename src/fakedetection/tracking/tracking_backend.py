"""Hydra-selected adapter for the project's tracking backends."""

from importlib import import_module


_backend = None
_backend_name = None


def configure_backend(config):
    """Select ``text``/``file`` or ``mlflow`` and configure its storage path."""
    global _backend, _backend_name

    name = str(config.backend).lower()
    if name in {"text", "file"}:
        _backend_name = "text"
        _backend = import_module("fakedetection.tracking.file_tracking")
        _backend.set_tracking_directory(config.directory)
    elif name == "mlflow":
        _backend_name = "mlflow"
        _backend = import_module("fakedetection.tracking.tracking")
        _backend.set_tracking_uri(config.uri)
    else:
        raise ValueError(
            f"Unknown tracking.backend {name!r}; choose 'text' or 'mlflow'"
        )


def _call(function_name, *args, **kwargs):
    if _backend is None:
        raise RuntimeError("Call configure_backend() before using tracking")
    return getattr(_backend, function_name)(*args, **kwargs)


def set_experiment(*args, **kwargs):
    return _call("set_experiment", *args, **kwargs)


def build_cache_key(*args, **kwargs):
    return _call("build_cache_key", *args, **kwargs)


def find_cached_checkpoints(*args, **kwargs):
    return _call("find_cached_checkpoints", *args, **kwargs)


def find_best_model_by_val_loss(*args, **kwargs):
    return _call("find_best_model_by_val_loss", *args, **kwargs)


def train_with_tracking(*args, **kwargs):
    return _call("train_with_tracking", *args, **kwargs)


def log_epoch_details(*args, **kwargs):
    return _call("log_epoch_details", *args, **kwargs)


def log_training_statistics(*args, **kwargs):
    return _call("log_training_statistics", *args, **kwargs)


def log_test_statistics(*args, **kwargs):
    return _call("log_test_statistics", *args, **kwargs)


def log_metric(*args, **kwargs):
    return _call("log_metric", *args, **kwargs)


def log_haar_augmentation(*args, **kwargs):
    return _call("log_haar_augmentation", *args, **kwargs)


def log_haar_statistics(*args, **kwargs):
    return _call("log_haar_statistics", *args, **kwargs)


def start_run(*args, **kwargs):
    return _call("start_run", *args, **kwargs)


def set_tag(*args, **kwargs):
    return _call("set_tag", *args, **kwargs)


def log_params(*args, **kwargs):
    return _call("log_params", *args, **kwargs)
