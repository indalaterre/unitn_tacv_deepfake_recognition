import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from tqdm import tqdm

from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from fakedetection.models import load_detector
from fakedetection.checkpoints import save_checkpoint
from fakedetection.tracking.tracking_backend import log_epoch_details, log_training_statistics, log_metric
from fakedetection.datasets import CenterCropPyramidFlowDataset, RandomCropPyramidFlowDataset


def train(config, train_hyperparams, dataset_params):
    device = config.device
    backbone_name = config.backbone_name

    use_gelu_activation = bool(config.training.score.use_gelu)

    backbone, classification_model = load_detector(backbone_name=backbone_name,
                                                   device=device,
                                                   use_gelu=use_gelu_activation)

    lr = train_hyperparams['lr']
    epochs = train_hyperparams['epochs']
    patience = train_hyperparams['patience']
    batch_size = train_hyperparams['batch_size']
    val_batch_size = train_hyperparams['val_batch_size']

    train_loader, val_loader = split_dataset(device=device,
                                             batch_size=batch_size,
                                             val_batch_size=val_batch_size,
                                             dataset_params=dataset_params)

    print(
        f"Training on {len(train_loader)} batches / Validating on {len(val_loader)} batches. Batch size is {batch_size}")

    total_batches = len(train_loader)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(classification_model.parameters(), lr=lr)

    best_epoch = 0
    best_head = None
    best_validation_loss = float('inf')

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        epoch_loss_total = 0
        epoch_processed_videos = 0

        classification_model.train()

        with tqdm(total=total_batches,
                  desc=f'Epoch {epoch}/{epochs}',
                  unit='batch',
                  dynamic_ncols=True
                  ) as progress:

            gpu_stats = {}
            next_gpu_sample = 0.0

            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                predictions = feed_batch_in_model(backbone, classification_model, batch, device)

                labels = batch['label'].to(device=device, dtype=torch.float32, non_blocking=True)

                loss = criterion(predictions, labels)
                loss.backward()

                optimizer.step()

                epoch_loss_total += loss.item() * labels.size(0)
                epoch_processed_videos += labels.size(0)

                if torch.device(device).type == 'cuda' and time.monotonic() >= next_gpu_sample:
                    gpu_stats['GPU'], gpu_stats['VRAM_peak'] = calculate_hardware_info(device)
                    next_gpu_sample = time.monotonic() + 2.0

                progress.set_postfix(avg_loss=f"{epoch_loss_total / epoch_processed_videos:.4g}",
                                     **gpu_stats,
                                     refresh=False)

                progress.update()

            avg_loss = epoch_loss_total / epoch_processed_videos
            progress.set_postfix(avg_loss=f"{avg_loss:.4g}", val_loss="running")

            ## VALIDATION PHASE
            validation_started = time.perf_counter()
            val_loss, f1 = run_validation(backbone, classification_model, val_loader, criterion, device)
            val_seconds = time.perf_counter() - validation_started

            progress.set_postfix(
                avg_loss=f"{avg_loss:.4g}",
                val_loss=f"{val_loss:.4g}",
                f1_score=f"{f1:.4g}"
            )

            epoch_seconds = time.perf_counter() - epoch_started
            log_epoch_details(epoch, epoch_seconds, val_seconds)

            ## Checking the early stop
            if val_loss < best_validation_loss:
                best_epoch = epoch
                best_validation_loss = val_loss

                best_head = {
                    key: value.detach().to(device='cpu', copy=True)
                    for key, value in classification_model.state_dict().items()
                }

            log_training_statistics(epoch_number=epoch,
                                    statistics={
                                        'loss': avg_loss,
                                        'f1_score': f1,
                                        'validation_loss': val_loss,
                                    })

            if epoch - best_epoch >= patience:
                print(
                    f"Early stopping at epoch {best_epoch} after {patience} epochs without improvements"
                )

                break

        print(f'Best epoch is {best_epoch} with val_loss {best_validation_loss:.4g}')

    if best_head is None:
        raise RuntimeError("Training finished without a best checkpoint")

    log_metric('best_validation_loss', best_validation_loss)

    return {
        'model_head': best_head,
        'best_epoch': best_epoch,
        'use_gelu': use_gelu_activation,
        'best_validation_loss': best_validation_loss
    }


def split_dataset(device,
                  dataset_params,
                  batch_size=32,
                  val_batch_size=32,
                  seed=42,
                  val_size=.2):
    n_workers = dataset_params['workers']

    train_dataset = RandomCropPyramidFlowDataset(assets_dir=dataset_params['folder_path'],
                                                 sub_percentage=dataset_params['subset_percentage'],
                                                 wavelet_replacement=dataset_params['wavelet_swap'])

    val_dataset = CenterCropPyramidFlowDataset(assets_dir=dataset_params['folder_path'],
                                               subset_indices=train_dataset.get_subset_indices(),
                                               sub_percentage=dataset_params['subset_percentage'],
                                               wavelet_replacement=False)

    splitter = StratifiedGroupKFold(n_splits=int(1 / val_size),
                                    shuffle=True,
                                    random_state=seed)

    labels, source_videos = train_dataset.get_splitting_metadata()

    train_idx, val_idx = next(splitter.split(train_dataset,
                                             y=labels,
                                             groups=source_videos))

    train_loader = DataLoader(Subset(train_dataset, train_idx),
                              shuffle=True,
                              batch_size=batch_size,
                              num_workers=n_workers,
                              pin_memory=device != 'cpu')
    val_loader = DataLoader(Subset(val_dataset, val_idx),
                            batch_size=val_batch_size,
                            num_workers=n_workers,
                            pin_memory=device != 'cpu')

    return train_loader, val_loader


def feed_batch_in_model(backbone, head, batch, device):
    visual_features = encode_clips(backbone, batch['clip'], device)
    return head(visual_features).squeeze(-1)


def encode_clips(backbone, clips, device):
    backbone_dtype = next(backbone.parameters()).dtype
    pixels = (clips
              .to(device=device, dtype=backbone_dtype, non_blocking=True)
              # This is needed to feed the backbone with a tensor [Channel, Height, Width]
              .transpose(1, 2)
              .contiguous())

    with torch.no_grad():
        features = backbone(pixels).last_hidden_state
    return features.float()


@torch.inference_mode()
def run_validation(backbone, head, loader, criterion, device):
    head.eval()
    total_loss = 0.0
    total_examples = 0

    all_labels, all_prediction = [], []

    for batch in loader:
        labels = batch['label'].to(device=device, dtype=torch.float32, non_blocking=True)

        predictions = feed_batch_in_model(backbone, head, batch, device)
        loss = criterion(predictions, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

        all_labels.extend(labels.long().cpu().tolist())
        all_prediction.extend((predictions > 0).long().cpu().tolist())

    if total_examples == 0:
        raise ValueError("The validation loader is empty")

    avg_loss = total_loss / total_examples
    f1 = f1_score(all_labels, all_prediction, pos_label=1, zero_division=0)

    return avg_loss, f1


def persist_head(head_state_dict,
                 path,
                 random_crop):
    if path is None:
        return None
    checksum = save_checkpoint({
        'model_head': head_state_dict,
        'random_crop': random_crop,
    }, path)
    print(f'Model saved to {path} (SHA-256: {checksum})')
    return checksum

def calculate_hardware_info(device):
    # Peak tensor memory allocated by this process since the last reset.
    peak_allocated = torch.cuda.max_memory_allocated(device)
    total = torch.cuda.get_device_properties(device).total_memory

    vram = f'{peak_allocated / total:.1%}'

    try:
        gpu = f'{torch.cuda.utilization(device)}%'
    except Exception:
        gpu = 'N/A'

    return gpu, vram


