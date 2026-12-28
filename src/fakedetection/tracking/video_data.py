import json
import torch
import pathlib
import torch.nn.functional as functional

from collections import defaultdict


class VideoDataTracking:

    def __init__(self):
        self.videos = defaultdict(list)

    def update(self, video_ids, logits, labels):
        logits = logits.detach().float().cpu().reshape(-1).tolist()
        labels = labels.detach().cpu().reshape(-1).tolist()

        for video_id, logit, label in zip(
            video_ids, logits, labels, strict=True
        ):
            self.videos[str(video_id)].append(
                {"logit": logit, "label": int(label)}
            )

    def save(self, output_path, model_name, checkpoint_id):

        output_path = pathlib.Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as file:
            for video_id, windows in self.videos.items():
                labels = {window["label"] for window in windows}
                if len(labels) != 1:
                    raise ValueError(f"Inconsistent labels for {video_id}")

                label = labels.pop()
                logits = torch.tensor(
                    [window["logit"] for window in windows],
                    dtype=torch.float32,
                )

                targets = torch.full_like(logits, float(label))

                mean_logit = logits.mean()
                probability = torch.sigmoid(mean_logit).item()

                video_loss = functional.binary_cross_entropy_with_logits(
                    mean_logit, torch.tensor(float(label))
                ).item()

                mean_window_loss = functional.binary_cross_entropy_with_logits(
                    logits, targets
                ).item()

                record = {
                    "video_id": video_id,
                    "label": label,
                    "mean_logit": mean_logit.item(),
                    "probability": probability,
                    "prediction": int(mean_logit.item() > 0),
                    "video_loss": video_loss,
                    "mean_window_loss": mean_window_loss,
                    "logit_std": logits.std(unbiased=False).item(),
                    "num_windows": len(windows),
                    "window_logits": logits.tolist(),
                    "model_name": model_name,
                    "checkpoint_id": checkpoint_id,
                }

                file.write(json.dumps(record) + "\n")