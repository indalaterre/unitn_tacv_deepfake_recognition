# Fake Video Detection

PyTorch project for binary real-versus-deepfake video classification. It uses a frozen video/image backbone to extract features and trains a small classification head on sampled video windows.

## Models and preprocessing

Available backbones:

- `dinov2` - DINOv2-base applied frame by frame through a video adapter.
- `3d-vit` - VideoMAE-base.

The classifier head is trained with `BCEWithLogitsLoss`; the backbone weights are frozen. Videos are divided into 16-frame windows by default and resized to 224 x 224. Training uses random crops, while validation uses center crops. Optional Haar wavelet band replacement augments fake training clips.

Labels are `0` for fake and `1` for real.

## Requirements and installation

- Python 3.13 or newer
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

## MLflow tracking

Start the local tracking server and PostgreSQL backend from the project root:

```bash
docker compose up --build -d
```

The UI is at [http://localhost:5000](http://localhost:5000). By default, the tracking URI is `http://localhost:5000`; override it with `MLFLOW_TRACKING_URI` or `tracking.uri=...`.

The Compose file uses a local-development default database password. Set `MLFLOW_POSTGRES_PASSWORD` in your local environment for a custom password; do not commit secrets.

Training checkpoints are logged as `checkpoints/best_head.pt` in MLflow and also saved locally under `outputs/checkpoints/<run-id>/best_head.pt`. The checkpoint contains the best validation-loss head state, backbone name, best epoch, and best validation loss.

## Training

Run the default Hydra configuration:

```bash
uv run python src/main.py
```

Override configuration values on the command line:

```bash
uv run python src/main.py dataset.subset.percentage=0.4 training.batch_size=8
```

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

The evaluator selects the completed MLflow run with the lowest logged `best_validation_loss`, downloads its checkpoint, and evaluates it on Celeb-DF v2. Test loss and F1 are currently computed per video window (not after aggregating windows into one prediction per video). Results are logged in a separate MLflow evaluation run.

Hydra test settings can be overridden, for example:

```bash
uv run python src/test_main.py test.batch_size=16 test.workers=4
```

## Tests

Tests are under `tests/`. Training and evaluation smoke tests use real datasets, model weights, KaggleHub, and MLflow, so they require those resources to be configured and may take substantial time.