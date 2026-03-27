import torch
import torch.nn as nn
import gymnasium
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

import config


class EfficientNetFeatureExtractor(BaseFeaturesExtractor):
    """SB3-compatible feature extractor that projects EfficientNet features.

    The environment already outputs 1280-dim EfficientNet features as
    observations. This extractor applies a learned projection to a
    smaller dimension for the policy/value networks.
    """

    def __init__(self, observation_space: gymnasium.spaces.Box,
                 features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        input_dim = observation_space.shape[0]  # 1280

        if features_dim == input_dim:
            self.net = nn.Identity()
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, features_dim),
                nn.ReLU(),
            )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)
