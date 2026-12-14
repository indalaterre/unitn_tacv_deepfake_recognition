import hydra
import mlflow
from omegaconf import DictConfig

from fakedetection.datasets import CalebDFTestDataset
from fakedetection.test import test_with_tracking
from fakedetection.tracking import set_experiment, set_tracking_uri, find_best_model_by_val_loss


@hydra.main(config_path=".fakedetection/conf", config_name="config")
def test_main(config: DictConfig):

    set_tracking_uri(config.tracking.uri)
    experiment = set_experiment(config.tracking.experiment)

    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name="Celeb-DF test evaluation",) as run:
        dataset = CalebDFTestDataset()
        best_model_path, source_run_id = find_best_model_by_val_loss(experiment.experiment_id)

        mlflow.set_tag("evaluation_type", "test")
        mlflow.set_tag("source_training_run_id", source_run_id)

        test_with_tracking(config, best_model_path)

    return

if __name__ == "__main__":
    test_main()