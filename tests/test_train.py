import unittest

from main import main_train
from hydra import compose, initialize_config_module


class HydraSmokeTest(unittest.TestCase):

    def test_training_dinov2(self):

        with initialize_config_module(config_module="fakedetection.conf"):
            cfg = compose(
                config_name="config",
                overrides=[
                    "training.epochs=1",
                    "backbone_name=dinov2",
                    "dataset.subset.percentage=.01"]
            )

            main_train(cfg)

    def test_training_3d_vit(self):

        with initialize_config_module(config_module="fakedetection.conf"):
            cfg = compose(
                config_name="config",
                overrides=[
                    "training.epochs=1",
                    "backbone_name=3d-vit",
                    "dataset.subset.percentage=.01"]
            )

            main_train(cfg)

    def test_wavelet_training(self):

        with initialize_config_module(config_module="fakedetection.conf"):
            cfg = compose(
                config_name="config",
                overrides=[
                    "training.epochs=1",
                    "dataset.workers=0",
                    "dataset.subset.percentage=.01",
                    "dataset.preprocessing.wavelet_swap=true"
                ]
            )

            main_train(cfg)


if __name__ == "__main__":
    unittest.main()
