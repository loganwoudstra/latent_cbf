"""Build and load the Franka Dreamer world model (dreamer_offline.py --task franka checkpoints)."""

import gym
import numpy as np
import torch

from configs import DreamerConfig
from dreamerv3_torch import models


def build_wm(ep, device):
    config = DreamerConfig()
    config.device = device
    config.compile = False
    for c in (config.encoder, config.decoder):
        c["cnn_keys"], c["mlp_keys"] = "image|wrist_image", "obs_state"
    config.num_actions = ep["action"].shape[1]
    obs_space = gym.spaces.Dict({
        "image": gym.spaces.Box(0, 255, ep["image"].shape[1:], np.uint8),
        "wrist_image": gym.spaces.Box(0, 255, ep["wrist_image"].shape[1:], np.uint8),
        "obs_state": gym.spaces.Box(-np.inf, np.inf, ep["obs_state"].shape[1:], np.float32),
    })
    act_space = gym.spaces.Box(-1, 1, ep["action"].shape[1:], np.float32)
    return models.WorldModel(obs_space, act_space, 0, config).to(device), config


def load_wm(wm, path):
    sd = torch.load(path, map_location="cpu", weights_only=False)["agent_state_dict"]
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    sd = {k[len("_wm."):]: v for k, v in sd.items() if k.startswith("_wm.")}
    wm.load_state_dict(sd)
    wm.eval()
