import unittest

from test_main import test_main
from hydra import compose, initialize_config_module


class HydraEvaluationSmokeTest(unittest.TestCase):

    def test_evaluation(self):

        with initialize_config_module(config_module="fakedetection.conf"):
            cfg = compose(
                config_name="config",
                overrides=[
                    "backbone_name=dinov2",
                    "dataset.subset.percentage=.01"]
            )

            test_main(cfg)


if __name__ == "__main__":
    unittest.main()
