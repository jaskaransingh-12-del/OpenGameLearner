import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
from dataclasses import dataclass


logger = logging.getLogger("OpenGameLearner.Model")


# -------------------------------------------------
# Configuration
# -------------------------------------------------

@dataclass
class ModelConfig:

    board_size: int = 3
    input_planes: int = 3
    channels: int = 128
    residual_blocks: int = 10
    policy_outputs: int = 9
    value_hidden: int = 256
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# -------------------------------------------------
# Residual Block
# -------------------------------------------------

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)


    def forward(self, x):

        residual = x

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))

        x += residual

        return F.relu(x)


# -------------------------------------------------
# AlphaZero Network
# -------------------------------------------------

class AlphaZeroNet(nn.Module):

    VERSION = "3.0"

    def __init__(self, config: ModelConfig = ModelConfig()):

        super().__init__()

        logger.info("Initializing model on cpu")

        self.config = config
        self.device = torch.device(config.device)

        # Initial convolution
        self.input_conv = nn.Conv2d(
            config.input_planes,
            config.channels,
            kernel_size=3,
            padding=1
        )

        self.input_bn = nn.BatchNorm2d(config.channels)

        # Residual stack
        self.residual_layers = nn.ModuleList(
            [ResidualBlock(config.channels) for _ in range(config.residual_blocks)]
        )

        # Policy head
        self.policy_conv = nn.Conv2d(config.channels, 4, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(4)

        policy_features = 4 * config.board_size * config.board_size

        self.policy_fc = nn.Linear(policy_features, config.policy_outputs)

        # Value head
        self.value_conv = nn.Conv2d(config.channels, 2, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(2)

        value_features = 2 * config.board_size * config.board_size

        self.value_fc1 = nn.Linear(value_features, config.value_hidden)
        self.value_fc2 = nn.Linear(config.value_hidden, 1)

        self.to(self.device)

        self._initialize_weights()


    # -------------------------------------------------
    # Weight Initialization
    # -------------------------------------------------

    def _initialize_weights(self):

        for m in self.modules():

            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):

                nn.init.kaiming_normal_(m.weight)

                if m.bias is not None:
                    nn.init.zeros_(m.bias)


    # -------------------------------------------------
    # Forward Pass
    # -------------------------------------------------

    def forward(self, x):

        x = x.to(self.device)

        x = F.relu(self.input_bn(self.input_conv(x)))

        for block in self.residual_layers:
            x = block(x)

        # Policy
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = torch.flatten(p, 1)
        p = self.policy_fc(p)
        p = F.softmax(p, dim=1)

        # Value
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = torch.flatten(v, 1)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v))

        return p, v


    # -------------------------------------------------
    # Predict (used by MCTS)
    # -------------------------------------------------

    def predict(self, board):

        """
        board shape can be:
        [9]
        [3,3]
        """

        board = np.array(board).reshape(3, 3)

        # -----------------------------------------
        # Encode into 3 channels
        # -----------------------------------------

        player_plane = (board == 1).astype(np.float32)
        opponent_plane = (board == -1).astype(np.float32)
        empty_plane = (board == 0).astype(np.float32)

        encoded = np.stack(
            [player_plane, opponent_plane, empty_plane],
            axis=0
        )

        # shape -> [1,3,3,3]
        tensor = torch.tensor(encoded).unsqueeze(0).float()

        with torch.no_grad():

            policy, value = self.forward(tensor)

        policy = policy.cpu().numpy()[0]
        value = float(value.cpu())

        return policy, value