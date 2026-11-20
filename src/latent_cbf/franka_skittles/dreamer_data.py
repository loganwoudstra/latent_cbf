"""
Load FrankaSkittlesEnv trajectory files (collect_franka_skittles.py / eval_franka_il.py --save-dir) as offline
Dreamer episodes, the Franka counterpart of dreamerv3_torch.tools.fill_offline_dataset (which is Dubins-specific).

Each trajectory with T actions becomes an episode of T+1 steps, using the Dreamer convention that step t holds the
observation o_t and the action that led to it:

  image          (T+1, H, W, 3) uint8    front camera
  wrist_image    (T+1, H, W, 3) uint8    wrist camera
  obs_state      (T+1, 8)  float32       proprio: tcp pos, tcp quat wxyz, gripper width
  privileged_state (T+1, 8) float32      bag pos, bag quat, n_spilled (analysis only, not given to the model)
  action         (T+1, 7)  float32       a_{t-1}, normalised (see ActionNormalizer); zeros at t = 0
  failure        (T+1,)    float32       candy spilled in o_t, i.e. failures[t-1]; 0 at t = 0
  is_first / is_last / is_terminal, discount, reward

Episodes end by time limit, not termination, so is_terminal is always False.

Actions: as in the paper's hardware setup, the non-gripper dimensions are z-scored with dataset statistics, so the
safety actor's [-1, 1] output range is about +-1 std of the data rather than the full env range (where the data is
sparse). The binary gripper dimension is left as +-1. The statistics are saved next to the checkpoint and must be
used to map between env actions and world-model actions (nominal policy -> filter, filter -> env).
"""

import json
import pathlib
from collections import OrderedDict
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np
from tqdm import tqdm

GRIPPER_DIM = 6


class ActionNormalizer:
    """env action <-> world-model action. mode 'zscore' (non-gripper dims) or 'none'."""

    def __init__(self, mean, std, mode: str = "zscore"):
        self.mean, self.std, self.mode = np.asarray(mean, np.float32), np.asarray(std, np.float32), mode

    @classmethod
    def fit(cls, actions: np.ndarray, mode: str = "zscore"):
        mean, std = actions.mean(0), actions.std(0) + 1e-6
        mean[GRIPPER_DIM], std[GRIPPER_DIM] = 0.0, 1.0
        if mode == "none":
            mean, std = np.zeros_like(mean), np.ones_like(std)
        return cls(mean, std, mode)

    def normalize(self, a):
        return ((np.asarray(a, np.float32) - self.mean) / self.std).astype(np.float32)

    def denormalize(self, a):
        return (np.asarray(a, np.float32) * self.std + self.mean).astype(np.float32)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(dict(mode=self.mode, mean=self.mean.tolist(), std=self.std.tolist()), f, indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["mean"], d["std"], d["mode"])


def find_files(dirs: Sequence) -> List[pathlib.Path]:
    """All complete *.h5 files under the given directories (recursive), sorted."""
    files = []
    for d in dirs:
        d = pathlib.Path(d)
        files += [d] if d.suffix == ".h5" else sorted(d.rglob("*.h5"))
    assert files, f"no .h5 files in {list(dirs)}"
    return files


def _traj_refs(files) -> List[Tuple[pathlib.Path, str]]:
    refs = []
    for p in files:
        with h5py.File(p, "r") as f:
            refs += [(p, k) for k in sorted(f["trajectories"].keys())]
    return refs


def episode_from_group(g, normalizer: ActionNormalizer, failure_min_spilled: int = 1) -> Dict[str, np.ndarray]:
    actions = g["actions"][:]
    failures = g["failures"][:].astype(np.float32)
    if failure_min_spilled > 1:
        # relabel from the spill count (privileged_states[..., 7]); sticky like the env's flag
        n_spilled = np.maximum.accumulate(g["privileged_states"][1:, 7])
        failures = (n_spilled >= failure_min_spilled).astype(np.float32)
    T = len(actions)
    zeros = np.zeros(T + 1, np.float32)
    act = np.zeros((T + 1, actions.shape[1]), np.float32)
    act[1:] = normalizer.normalize(actions)
    is_first = np.zeros(T + 1, bool)
    is_first[0] = True
    is_last = np.zeros(T + 1, bool)
    is_last[-1] = True
    return dict(
        image=g["observations"][:],
        wrist_image=g["wrist_observations"][:],
        obs_state=g["states"][:].astype(np.float32),
        privileged_state=g["privileged_states"][:].astype(np.float32),
        action=act,
        failure=np.concatenate([[0.0], failures]).astype(np.float32),
        is_first=is_first,
        is_last=is_last,
        is_terminal=np.zeros(T + 1, bool),
        discount=np.ones(T + 1, np.float32),
        reward=zeros,
    )


def load_franka_episodes(dirs: Sequence, train_frac: float = 0.8, action_norm: str = "zscore",
                         max_trajs: int = None, normalizer: ActionNormalizer = None,
                         eval_only: bool = False,
                         failure_min_spilled: int = 1) -> Tuple[OrderedDict, OrderedDict, ActionNormalizer]:
    """
    Returns (train_episodes, eval_episodes, normalizer). The eval split is evenly spaced over the sorted list of
    trajectories, so it covers every source directory (scripted modes, each policy checkpoint) in proportion.
    The action statistics are fit on the training split only, unless ``normalizer`` is given (e.g. the
    action_norm.json saved with a checkpoint). ``eval_only`` skips loading the training episodes.
    """
    refs = _traj_refs(find_files(dirs))
    if max_trajs:
        refs = [refs[i] for i in np.linspace(0, len(refs) - 1, min(max_trajs, len(refs))).astype(int)]
    n = len(refs)
    n_eval = n - int(train_frac * n)
    eval_idx = set(np.linspace(0, n - 1, n_eval).astype(int).tolist()) if n_eval > 0 else set()

    if normalizer is None:
        acts = []
        for i, (p, k) in enumerate(refs):
            if i not in eval_idx:
                with h5py.File(p, "r") as f:
                    acts.append(f["trajectories"][k]["actions"][:])
        normalizer = ActionNormalizer.fit(np.concatenate(acts), action_norm)

    train, evals = OrderedDict(), OrderedDict()
    open_file, f = None, None
    for i, (p, k) in enumerate(tqdm(refs, desc="Loading Franka episodes", ncols=0, leave=False)):
        if eval_only and i not in eval_idx:
            continue
        if p != open_file:
            if f is not None:
                f.close()
            f, open_file = h5py.File(p, "r"), p
        ep = episode_from_group(f["trajectories"][k], normalizer, failure_min_spilled)
        name = f"{p.parent.name}/{p.stem}/{k}"
        (evals if i in eval_idx else train)[name] = ep
    if f is not None:
        f.close()
    return train, evals, normalizer


def summarize(episodes: Dict) -> str:
    steps = sum(len(e["action"]) for e in episodes.values())
    fail = sum(e["failure"].sum() for e in episodes.values()) / max(steps, 1)
    n_fail_eps = sum(e["failure"].any() for e in episodes.values())
    return f"{len(episodes)} episodes, {steps} steps, {n_fail_eps} with a spill, {fail:.1%} failure steps"
