import torch
import hydra
import random
import numpy as np

from omegaconf import DictConfig

from fakedetection import train
from fakedetection.tracking.tracking_backend import configure_backend, set_experiment, build_cache_key, \
    find_cached_checkpoints, train_with_tracking


@hydra.main(
    config_path="fakedetection/conf",
    config_name="config",
)
def main_train(config: DictConfig):
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    train_hyperparams = {
        'lr': config.training.lr,
        'epochs': config.training.epochs,
        'patience': config.training.patience,
        'batch_size': config.training.batch_size,
        'val_batch_size': config.test.batch_size,
    }

    dataset_params = {
        'workers': config.dataset.workers,
        'folder_path': config.dataset.path,
        'subset_percentage': config.dataset.subset.percentage,
        'wavelet_swap': config.dataset.preprocessing.wavelet_swap
    }

    if config.tracking.enabled:
        configure_backend(config.tracking)
        experiment = set_experiment(config.tracking.experiment)

        cache_key = build_cache_key(config)
        if config.tracking.reuse_completed:
            cached_path = find_cached_checkpoints(experiment.experiment_id, cache_key)

            if cached_path is not None:
                print(f"Found cached checkpoint: {cached_path}")
                return True

        train_with_tracking(cache_key, config, train_hyperparams, dataset_params, train.train)
        return True

    train.train(config=config,
                dataset_params=dataset_params,
                train_hyperparams=train_hyperparams)

    return True


if __name__ == "__main__":
    main_train()
