import hydra
import pathlib
from omegaconf import DictConfig

from fakedetection.test import test_with_tracking
from fakedetection.tracking.tracking_backend import (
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

    configurations = [
        ("dinov2", False, False),
        ("dinov2", False, True),
        ("3d-vit", False, False),
        ("3d-vit", False, True),
        ("3d-vit", True, False),
        ("3d-vit", True, True),
    ]
    checkpoints = [
        (backbone, use_haar, use_gelu, *find_best_model_by_val_loss(
            experiment.experiment_id,
            backbone_name=backbone,
            haar_enabled=use_haar,
            gelu_enabled=use_gelu
        ))
        for backbone, use_haar, use_gelu in configurations
    ]

    # Both models see exactly the same video windows.
    results = []
    for checkpoint_config in checkpoints:
        backbone = checkpoint_config[0]
        use_haar = checkpoint_config[1]
        use_gelu = checkpoint_config[2]
        checkpoint = checkpoint_config[3]
        source_run_id = checkpoint_config[4]

        haar_name = str(use_haar).lower()
        gelu_name = str(use_gelu).lower()
        name = f"{backbone}-haar-{haar_name}-gelu-{gelu_name}"
        with start_run(experiment_id=experiment.experiment_id,
                       run_name=f"GenBust-200k-mini test {name}",
                       tags={"evaluation_type": "test"}
                       ) as run:
            set_tag("source_training_run_id", source_run_id)

            prediction_path = pathlib.Path('outputs/predictions') / f'{run.info.run_id}.jsonl'

            print(f'Starting test of experiment {name}')
            metrics = test_with_tracking(config=config,
                                         best_model_path=checkpoint,
                                         prediction_path=prediction_path,
                                         source_run_id=source_run_id)
        results.append((name, metrics))

    print("\nGenBust-200k-mini video-level comparison")
    for name, metrics in results:
        print(
            f"{name}: accuracy={metrics['accuracy']:.4f}, "
            f"F1(fake)={metrics['f1_fake']:.4f}, "
            f"F1(real)={metrics['f1_real']:.4f}, "
            f"video BCE={metrics['loss']:.4f}"
        )
    return results

if __name__ == "__main__":
    test_main()
