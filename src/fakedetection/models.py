import torch
import torch.nn as nn
import torch.nn.functional as func

from transformers.modeling_outputs import BaseModelOutput
from transformers import AutoConfig, AutoModel, VideoMAEModel


def load_detector(device,
                  backbone_name,
                  use_gelu=False):

    backbone, config, num_tokens = get_backbone(backbone_name)
    backbone.to(device)
    backbone.eval()
    backbone.requires_grad_(False)

    classification_head = VideoClassificationHead(num_tokens=num_tokens,
                                                  use_gelu=use_gelu,
                                                  hidden_size=config.hidden_size).to(device)

    return backbone, classification_head

def resolve_backbone(model_id):
    aliases = {
        'dinov2': 'facebook/dinov2-base',
        '3d-vit': 'MCG-NJU/videomae-base'
    }

    revisions = {
        'dinov2': 'f9e44c814b77203eaa57a6bdbbd535f21ede1415',
        '3d-vit': 'dc740ceda42fce44faed2ea03c6d447db72f6af9'
    }

    model_id = str(model_id)
    model_name = aliases.get(model_id.lower(), model_id)

    return model_name, revisions[model_id]

def get_backbone(backbone_name):
    model_id, revision = resolve_backbone(backbone_name)
    config = AutoConfig.from_pretrained(model_id, revision=revision)

    if config.model_type == 'videomae': # This is the 3D-ViT
        backbone = VideoMAEModel.from_pretrained(model_id, revision=revision, config=config)
        num_tokens = backbone.embeddings.num_patches
    elif config.model_type in {'dinov2', 'dinov2_with_registers'}:
        num_tokens = 16
        backbone = DINOVideoAdapter(AutoModel.from_pretrained(model_id, revision=revision), config=config)
    else:
        raise ValueError(f'Unsupported backbone type {config.model_type!r}. Use VideoMAE (3D-ViT) or DINOv2.')

    return backbone, config, num_tokens


'''
    This class is important to make DINOv2 (which only accepts images) be able also to digest videos
'''
class DINOVideoAdapter(nn.Module):
    def __init__(self, encoder, config):
        super().__init__()

        self.encoder = encoder
        self.patch_size = self.encoder.config.patch_size
        self.patch_h, self.patch_w = (self.patch_size, self.patch_size) \
            if isinstance(self.patch_size, int ) else self.patch_size


        # Since DINOv2 is trained on ImageNet images we need to normalize frame based on it
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711])
        image_mean = torch.tensor([0.485, 0.456, 0.406])
        image_std = torch.tensor([0.229, 0.224, 0.225])

        self.register_buffer('scale', (std / image_std).view(3, 1, 1))
        self.register_buffer('offset', ((mean - image_mean) / image_std).view(3, 1, 1))

    def forward(self, video_sequence):
        batch_size, frames = video_sequence.shape[:2]
        pixels = video_sequence.flatten(0, 1) * self.scale + self.offset

        tokens = self.encoder(pixel_values=pixels).last_hidden_state
        return BaseModelOutput(last_hidden_state=tokens[:, 0].reshape(batch_size, frames, -1))

        '''
        THIS IS NEEDED FOR THE TEMPORAL ATTENTION
        
        grid_h, grid_w = pixels.shape[-2] // self.patch_h, pixels.shape[-1] // self.patch_w
        num_patches = grid_h * grid_w

        patches = tokens[:, -num_patches:]
        hidden_size = patches.shape[-1]
        patches = patches.transpose(1, 2).reshape(batch_size * frames, hidden_size, grid_h, grid_w)

        pooled = nn.functional.adaptive_avg_pool2d(patches, (None, None))
        '''


## This is the classification head from paper https://arxiv.org/abs/2504.20669
class VideoClassificationHead(nn.Module):

    def __init__(self, hidden_size, num_tokens, use_gelu=False):
        super().__init__()

        self.fc1 = nn.Linear(num_tokens, 8)
        self.fc2 = nn.Linear(hidden_size, 512)
        self.fc3 = nn.Linear(self.fc1.out_features * self.fc2.out_features, 1)

        self.prototype = ScoreLayer(input_dim=self.fc3.out_features,
                                    num_centers=1,
                                    use_gelu=use_gelu)

    def forward(self, x):
        # X has a shape of Batch, Num_Tokens, Hidden_Size
        x = self.fc1(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.fc2(x).flatten(1)

        return self.prototype(self.fc3(x))


## This is the final layer of the classification head from the paper https://arxiv.org/abs/2504.20669
class ScoreLayer(nn.Module):

    def __init__(self, input_dim, num_centers, use_gelu=False):
        super().__init__()

        self.input_dim = input_dim
        self.num_centers = num_centers

        self.log_sigmas = nn.Parameter(torch.zeros(num_centers), requires_grad=True)
        self.centers = nn.Parameter(torch.zeros(num_centers, input_dim), requires_grad=True)

        self.log_sigmas_activation = func.gelu if use_gelu else func.relu

    def forward(self, x):
        batch_size = x.size(0)

        out = x.view(batch_size, self.input_dim, 1, 1)
        centers = self.centers[None, :, :, None, None]

        diff = out.unsqueeze(1) - centers

        sign = torch.sign(torch.sum(diff, dim=2))  # B, K, 1, 1
        squared_diff = torch.sum(diff**2, dim=2)  # B, K, 1, 1

        log_sigmas = self.log_sigmas_activation(self.log_sigmas)
        denominator = 2 * torch.exp(2 * log_sigmas)
        part1 = (sign * squared_diff) / denominator.view(1, -1, 1, 1)

        part2 = self.input_dim * log_sigmas
        part2 = part2.view(1, -1, 1, 1)

        scores = part1 + part2
        return scores.sum(dim=(1, 2, 3)).view(-1, 1)  # [batch, 1]



