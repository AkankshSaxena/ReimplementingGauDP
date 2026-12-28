import torch
from torch import nn
from torch.nn import functional
from torchvision.models import resnet18
from .config import cond_dim, feature_dim, num_cameras, obs_horizon


class ObservationEncoder(nn.Module):
    def __init__(self, rgb_only=True, cameras=num_cameras, image_size=None, point_dim=3):
        self.image_size = image_size
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Linear(512, feature_dim)
        input_dim = cameras * feature_dim + 36
        if not rgb_only:
            self.point_encoder = nn.Sequential(
                nn.Linear(point_dim, 64),
                nn.ReLU(),
                nn.Linear(64,128),
                nn.ReLU(),
                nn.Linear(128,feature_dim)
            )
            input_dim = input_dim + feature_dim

        self.fusion = nn.Sequential(
            nn.Linear(obs_horizon * input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, cond_dim)
        )

    def forward(self, obs):
        rgb = obs["rgb"]
        state = obs["state"]
        batch, frames, cameras, channels, height, width = rgb.shape
        x = rgb.reshape(batch * frames * cameras, channels, height, width).float() / 255.0
        if self.image_size:
            image_size = self.image_size
            x = functional.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
        features = self.backbone(x).reshape(batch, frames, cameras * feature_dim)
        features = torch.cat([features, state], dim=-1)
        if hasattr(self, "point_encoder"):
            points = obs["pointcloud"]
            point_features = self.point_encoder(points).amax(dim=-2)
            features = torch.cat([features, point_features], dim=-1)
        return self.fusion(features.flatten(start_dim=1))
