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

    with start_run(experiment_id=experiment.experiment_id,
                   run_name="Celeb-DF test evaluation",
                   tags={"evaluation_type": "test"}):
        best_model_path, source_run_id = find_best_model_by_val_loss(experiment.experiment_id)

        set_tag("source_training_run_id", source_run_id)

        test_with_tracking(config, best_model_path)

    return

if __name__ == "__main__":
    test_main()
