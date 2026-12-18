# Fake Video Detection

PyTorch project for binary real-versus-deepfake video classification. It uses a frozen video/image backbone to extract features and trains a small classification head on sampled video windows.

## Models and preprocessing

Available backbones:

- `dinov2` - DINOv2-base applied frame by frame through a video adapter.
- `3d-vit` - VideoMAE-base.

The classifier head is trained with `BCEWithLogitsLoss`; the backbone weights are frozen. Videos are divided into 16-frame windows by default and resized to 224 x 224. Training uses random crops, while validation uses center crops. Optional Haar wavelet band replacement augments fake training clips.

Labels are `0` for fake and `1` for real.

## Requirements and installation

- Python 3.12 or newer (3.12 is the project default)
- [`uv`](https://docs.astral.sh/uv/)
- A CUDA-capable GPU is recommended; CPU execution can be selected with a Hydra override.

From the project root:

```bash
uv sync
```

The first training run may download the configured Hugging Face backbone weights.

## Dataset setup

Training expects MP4 files directly inside these folders:

```text
assets/
├── real_panda/
└── pyramidflow_test/
```

Set `dataset.path` in `src/fakedetection/conf/config.yaml` to the parent directory if your assets are elsewhere. The training dataset creates multiple windows per usable video. Train/validation splitting uses `StratifiedGroupKFold` and groups matching real/fake videos by filename stem to keep their windows and counterparts in one split.

The separate Celeb-DF v2 evaluation dataset is downloaded by `CalebDFTestDataset` into `assets/test`. The loader recognizes `Celeb-real` and `YouTube-real` as real, and `Celeb-synthesis` as fake. KaggleHub authentication is required; configure it using Kaggle's supported local credentials or `KAGGLE_API_TOKEN`. Do not commit credentials.

## Experiment tracking

Choose the backend with the Hydra setting `tracking.backend`. The default is `text`, which writes run metadata, configuration, parameters, tags, metrics, and checkpoint artifacts to files. Set `tracking.backend=mlflow` to use the MLflow server instead.

For text tracking, records are stored under `outputs/tracking/experiments/` by default; override `tracking.directory` to choose another directory. For MLflow, configure `tracking.uri` or set `MLFLOW_TRACKING_URI`. Checkpoint files go under `tracking.checkpoint_path` for either backend. Use persistent shared directories on a cluster.

Each run contains `run.json`, `configuration.json`, `params.json`, `tags.json`, and append-only `metrics.jsonl` files. Checkpoints are saved under `outputs/checkpoints/<run-id>/best_head.pt` and copied into the run's `artifacts/checkpoints/` directory. The checkpoint contains the best validation-loss head state, backbone name, best epoch, and best validation loss.

## Training

Run the default Hydra configuration:

```bash
uv run python src/main.py
```

Override configuration values on the command line:

```bash
uv run python src/main.py dataset.subset.percentage=0.4 training.batch_size=8
```

Choose the tracking backend and its directories with Hydra overrides:

```bash
python src/main.py \
  tracking.backend=text \
  tracking.directory=/path/to/persistent/tracking \
  tracking.checkpoint_path=/path/to/persistent/checkpoints
```

For MLflow, select `tracking.backend=mlflow` and set `tracking.uri` to the reachable tracking server or SQLite URI.

Run a four-job sweep across both backbones and Haar augmentation settings:

```bash
uv run python src/main.py --multirun \
  'backbone_name=dinov2,3d-vit' \
  'dataset.preprocessing.wavelet_swap=false,true'
```

The default configuration uses the full dataset, batch size 4, 10 epochs, a learning rate of `0.001`, and early stopping with patience 3. The training loader shuffles its samples; the validation loader does not.

## Test evaluation

After at least one successful training run has logged a checkpoint, authenticate with Kaggle and run:

```bash
uv run python src/test_main.py
```

The evaluator selects the lowest-validation-loss completed checkpoint for each of DINOv2 without Haar and 3D-ViT with Haar. Both are evaluated on the same Celeb-DF v2 windows and logged as separate test runs linked to their training runs. Each window votes for a class and the majority determines the video prediction. Ties use the mean logit, with zero assigned to class 0. Accuracy and F1 for both real and fake are computed per video. Test loss averages binary cross-entropy over each video's windows, then averages over videos. It measures window confidence and can differ from the majority-vote result.

Hydra test settings can be overridden, for example:

```bash
uv run python src/test_main.py test.batch_size=16 test.workers=4
```

## Tests

Tests are under `tests/`. Training and evaluation smoke tests use real datasets, model weights, and KaggleHub, so they require those resources to be configured and may take substantial time.
