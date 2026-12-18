import hydra
from omegaconf import DictConfig

from fakedetection.test import test_with_tracking
from fakedetection.tracking_backend import (
    configure_backend,
    find_best_model_by_val_loss,
    set_experiment,
    set_tag,
    start_run,
)


@hydra.main(config_path="fakedetection/conf", config_name="config")
def test_main(config: DictConfig):
    configure_backend(config.tracking)
    experiment = set_experiment(config.tracking.experiment)

    configurations = [("dinov2", False), ("3d-vit", True)]
    checkpoints = [
        (backbone, haar, *find_best_model_by_val_loss(
            experiment.experiment_id, backbone_name=backbone, haar_enabled=haar
        ))
        for backbone, haar in configurations
    ]

    # Both models see exactly the same video windows.
    results = []
    for backbone, haar, checkpoint, source_run_id in checkpoints:
        name = f"{backbone}-haar-{str(haar).lower()}"
        with start_run(experiment_id=experiment.experiment_id,
                       run_name=f"GenBust-200k-mini test {name}",
                       tags={"evaluation_type": "test"}):
            set_tag("source_training_run_id", source_run_id)

            print(f'Starting test of experiment {name}')
            metrics = test_with_tracking(config, checkpoint)
        results.append((name, metrics))

    print("\nGenBust-200k-mini video-level comparison")
    for name, metrics in results:
        print(
            f"{name}: accuracy={metrics['accuracy']:.4f}, "
            f"F1(fake)={metrics['f1_fake']:.4f}, "
            f"F1(real)={metrics['f1_real']:.4f}, "
            f"mean window BCE/video={metrics['loss']:.4f}"
        )
    return results

if __name__ == "__main__":
    test_main()
