import argparse
import os
import sys
import pprint

import gymnasium #as gym
import gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)
from dreamerv3_torch import models
from dreamerv3_torch import tools
import ruamel.yaml as yaml
import wandb
from PyHJ.data import Collector, VectorReplayBuffer, BehaviorCollector
from PyHJ.env import DummyVectorEnv
from PyHJ.exploration import GaussianNoise
from PyHJ.trainer import offpolicy_trainer
from PyHJ.utils import TensorboardLogger, WandbLogger
from PyHJ.utils.net.common import Net
from PyHJ.utils.net.continuous import Actor, Critic
import PyHJ.reach_rl_gym_envs as reach_rl_gym_envs

from termcolor import cprint
from datetime import datetime
import pathlib
from pathlib import Path
import collections
from PIL import Image
import io
from PyHJ.data import Batch
import matplotlib.pyplot as plt
from configs import DreamerConfig, Config, get_diffusion_config
from dreamer_offline import make_dataset
from configs.paths import DIFFUSION_DIR, DREAMER_DIR, TRAJS_DIR
from controllers.factory import create_controller_from_config





def setup_dubins(exp_config, config):
    env = gymnasium.make(config.task, params = [config])
    config.num_actions = env.action_space.n if hasattr(env.action_space, "n") else env.action_space.shape[0]
    wm = models.WorldModel(env.observation_space_full, env.action_space, 0, config)

    ckpt_path = config.rssm_ckpt_path
    checkpoint = torch.load(ckpt_path)
    state_dict = {k[14:]:v for k,v in checkpoint['agent_state_dict'].items() if '_wm' in k}
    wm.load_state_dict(state_dict)
    wm.eval()

    dp = create_controller_from_config(exp_config)

    config.batch_size = 1
    config.batch_length = 3
    expert_eps = collections.OrderedDict()
    expert_val_eps = collections.OrderedDict()
    tools.fill_offline_dataset(config, expert_eps, expert_val_eps)
    offline_dataset = make_dataset(expert_eps, config)

    env.set_wm(wm, offline_dataset, config, dp)
    return env, [wm, offline_dataset, config, dp]


def setup_franka(config):
    """Franka Skittles: world model from dreamer_offline.py --task franka, nominal policy from eval_franka_il.py's
    FrankaDiffusionPolicy, reset windows from the world model's training split."""
    from franka_skittles.world_model import build_wm, load_wm
    from franka_skittles.diffusion_policy import FrankaDiffusionPolicy
    from franka_skittles.dreamer_data import ActionNormalizer, load_franka_episodes, summarize

    ckpt = Path(config.rssm_ckpt_path)
    normalizer = ActionNormalizer.load(ckpt.parent / "action_norm.json")
    train_eps, _, _ = load_franka_episodes(config.dataset_dirs, config.num_train_trajs, normalizer=normalizer)
    print(f"Reset windows from: {summarize(train_eps)}")
    wm, wm_config = build_wm(next(iter(train_eps.values())), config.device)
    load_wm(wm, ckpt)
    for k in ("num_actions", "encoder", "decoder"):
        setattr(config, k, getattr(wm_config, k))
    dp = FrankaDiffusionPolicy(config.dp_run_dir, device=config.device) if config.dp_prob > 0 else None

    config.batch_size = 1
    config.batch_length = 3
    offline_dataset = make_dataset(train_eps, config)
    params = [wm, offline_dataset, config, dp, normalizer]
    return gymnasium.make(config.task, params=params), params


def setup_franka_dino(config):
    """Franka Skittles with the DINO-WM (scripts/dino_wm_train.py): reset windows read lazily from the training
    trajectories, margin rewards tanh(l / scale) with scale = median |l| over real training frames."""
    import json
    import h5py
    from franka_skittles.dino_wm import load_dino_wm, make_encoder
    from franka_skittles.diffusion_policy import FrankaDiffusionPolicy
    from franka_skittles.dreamer_data import ActionNormalizer, find_files, _traj_refs

    run = Path(config.dino_wm)
    wm, scale = load_dino_wm(run, config.device)
    normalizer = ActionNormalizer.load(run / "action_norm.json")
    enc = make_encoder(wm, config.device)
    refs = _traj_refs(find_files(config.dataset_dirs))
    if getattr(config, "episode_keep", None):  # manifest paths are relative to src/latent_cbf (dino3_wm_train.py's cwd)
        import os
        base = Path(__file__).resolve().parents[1]
        want = {(os.path.realpath(base / p), k) for p, k in json.load(open(config.episode_keep))["keep"]}
        refs = [(p, k) for p, k in refs if (os.path.realpath(p), k) in want]
        print(f"episode manifest {config.episode_keep}: {len(refs)} reset trajectories", flush=True)
    if scale is None:
        rng = np.random.default_rng(0); ls = []
        for i in rng.choice(len(refs), 200, replace=False):
            p, k = refs[i]
            with h5py.File(p, "r") as f:
                g = f["trajectories"][k]; ts = np.sort(rng.choice(g["observations"].shape[0], 25, replace=False))
                with torch.no_grad():
                    tok = enc(g[enc.h5_keys[0]][ts], g[enc.h5_keys[1]][ts])
                    prop = wm.norm_prop(torch.as_tensor(g["states"][ts], device=config.device, dtype=torch.float32))
                    ls.append(wm.margin(tok, prop).abs().cpu().numpy())
        scale = float(np.median(np.concatenate(ls)))
        json.dump(dict(scale=scale, note="median |l| over 5000 random real training frames"), open(run / "margin_scale.json", "w"))
    print(f"DINO-WM {run}: margin scale {scale:.3f}, {len(refs)} reset trajectories")
    config.num_actions = len(normalizer.mean)
    dp = FrankaDiffusionPolicy(config.dp_run_dir, device=config.device) if config.dp_prob > 0 else None
    params = [wm, enc, refs, config, dp, normalizer, scale]
    return gymnasium.make(config.task, params=params), params


def main(exp_config, config):
    if config.task == "franka-dino-wm":
        env, env_params = setup_franka_dino(config)
    elif config.task == "franka-wm":
        env, env_params = setup_franka(config)
    else:
        env, env_params = setup_dubins(exp_config, config)

    # check if the environment has control and disturbance actions:
    assert hasattr(env, 'action_space') #and hasattr(env, 'action2_space'), "The environment does not have control and disturbance actions!"
    config.state_shape = env.observation_space.shape or env.observation_space.n
    config.action_shape = env.action_space.shape or env.action_space.n
    config.max_action = env.action_space.high[0]



    train_envs = DummyVectorEnv(
        [lambda: gymnasium.make(config.task, params = env_params) for _ in range(config.training_num)]
    )
    test_envs = DummyVectorEnv(
        [lambda: gymnasium.make(config.task, params = env_params) for _ in range(config.test_num)]
    )


    # seed
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    train_envs.seed(config.seed)
    test_envs.seed(config.seed)
    # model

    actor_activation = torch.nn.ReLU
    critic_activation = torch.nn.ReLU

    if config.critic_net is not None:
        critic_net = Net(
            config.state_shape,
            config.action_shape,
            hidden_sizes=config.critic_net,
            activation=critic_activation,
            concat=True,
            device=config.device
        )
    else:
        # report error:
        raise ValueError("Please provide critic_net!")

    critic = Critic(critic_net, device=config.device).to(config.device)
    critic_optim = torch.optim.AdamW(critic.parameters(), lr=config.critic_lr, weight_decay=config.weight_decay_pyhj)

    log_path = None

    from PyHJ.policy import avoid_DDPGPolicy_annealing as DDPGPolicy

    print("DDPG under the Avoid annealed Bellman equation with no Disturbance has been loaded!")

    actor_net = Net(config.state_shape, hidden_sizes=config.control_net, activation=actor_activation, device=config.device)
    actor = Actor(
        actor_net, config.action_shape, max_action=config.max_action, device=config.device
    ).to(config.device)
    actor_optim = torch.optim.AdamW(actor.parameters(), lr=config.actor_lr)


    policy = DDPGPolicy(
    critic,
    critic_optim,
    tau=config.tau,
    gamma=config.gamma_pyhj,
    exploration_noise=GaussianNoise(sigma=config.exploration_noise),
    reward_normalization=config.rew_norm,
    estimation_step=config.n_step,
    action_space=env.action_space,
    actor=actor,
    actor_optim=actor_optim,
    actor_gradient_steps=config.actor_gradient_steps,
    )

    if config.no_gp:
        log_path = os.path.join(config.logdir, 'PyHJ/nogp')
    else:
        log_path = os.path.join(config.logdir+'/PyHJ/gp')


    # collector
    train_collector = BehaviorCollector(
        policy,
        train_envs,
        VectorReplayBuffer(config.buffer_size, len(train_envs)),
        exploration_noise=True
    )
    test_collector = Collector(policy, test_envs)

    if config.warm_start_path is not None:
        policy.load_state_dict(torch.load(config.warm_start_path))
        config.kwargs = config.kwargs + "warmstarted"

    epoch = 0



    if config.continue_training_epoch is not None:
        epoch = config.continue_training_epoch
        policy.load_state_dict(torch.load(
            os.path.join(
                log_path+"/epoch_id_{}".format(epoch),
                "policy.pth"
            )
        ))


    if config.continue_training_logdir is not None:
        policy.load_state_dict(torch.load(config.continue_training_logdir))
        epoch = config.continue_training_epoch


    def save_best_fn(policy, epoch=epoch):
        os.makedirs(log_path+"/epoch_id_{}".format(epoch), exist_ok=True)
        torch.save(
            policy.state_dict(), 
            os.path.join(
                log_path+"/epoch_id_{}".format(epoch),
                "policy.pth"
            )
        )


    def stop_fn(mean_rewards):
        return False


    if not os.path.exists(log_path+"/epoch_id_{}".format(epoch)):
        print("Just created the log directory!")
        # print("log_path: ", log_path+"/epoch_id_{}".format(epoch))
        os.makedirs(log_path+"/epoch_id_{}".format(epoch))

        
    logger = None
    warmup = 1

    for iter in range(warmup+config.total_episodes):
        if iter  < warmup:
            policy._gamma = 0 # for warmup the value fn
            policy.warmup = True
        else:
            policy._gamma = config.gamma_pyhj
            policy.warmup = False

        if config.continue_training_epoch is not None:
            print("epoch: {}, remaining epochs: {}".format(epoch//config.epoch, config.total_episodes - iter))
        else:
            print("epoch: {}, remaining epochs: {}".format(iter, config.total_episodes - iter))
        epoch = epoch + config.epoch
        print("log_path: ", log_path+"/epoch_id_{}".format(epoch))
        if config.total_episodes > 1:
            writer = SummaryWriter(log_path+"/epoch_id_{}".format(epoch)) #filename_suffix="_"+timestr+"_epoch_id_{}".format(epoch))
        else:
            if not os.path.exists(log_path+"/total_epochs_{}".format(epoch)):
                print("Just created the log directory!")
                print("log_path: ", log_path+"/total_epochs_{}".format(epoch))
                os.makedirs(log_path+"/total_epochs_{}".format(epoch))
            writer = SummaryWriter(log_path+"/total_epochs_{}".format(epoch)) #filename_suffix="_"+timestr+"_epoch_id_{}".format(epoch))
        if logger is None:
            logger = WandbLogger()
            logger.load(writer)
        logger = TensorboardLogger(writer)
        
        # import pdb; pdb.set_trace()
        result = offpolicy_trainer(
        policy,
        train_collector,
        test_collector,
        config.epoch,
        config.step_per_epoch,
        config.step_per_collect,
        config.test_num,
        config.batch_size_pyhj,
        update_per_step=config.update_per_step,
        stop_fn=stop_fn,
        save_best_fn=save_best_fn,
        logger=logger
        )
        
        save_best_fn(policy, epoch=epoch)
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_gp", action="store_true", default=False)
    parser.add_argument("--task", choices=["dubins", "franka"], default="dubins")
    # franka only
    parser.add_argument("--rssm-ckpt", type=str, default=str(DREAMER_DIR / "franka" / "rssm_ckpt_15999.pt"))
    parser.add_argument("--dino-wm", type=str, default=None, help="dino_wm_train.py run dir: use the DINO-WM instead of Dreamer")
    parser.add_argument("--dp-run-dir", type=str, default=str(DIFFUSION_DIR / "franka_il"))
    parser.add_argument("--dataset-dirs", nargs="+", default=[str(TRAJS_DIR / "franka_skittles_wm")])
    parser.add_argument("--dp-prob", type=float, default=0.5, help="Fraction of imagined episodes replaying the nominal chunk")
    parser.add_argument("--dp-shift-prob", type=float, default=0.0,
                        help="DINO-WM: fraction of DP-replay episodes whose chunk is shifted along the bag / vertically (diverse actions)")
    parser.add_argument("--data-act-prob", type=float, default=0.0,
                        help="DINO-WM: fraction of imagined episodes replaying the trajectory's own recorded actions (diverse actions)")
    parser.add_argument("--episode-keep", type=str, default=None,
                        help="json manifest {'keep': [[path, key], ...]}: start imagined episodes from these trajectories only")
    parser.add_argument("--margin-scale", type=float, default=1.0,
                        help="Dreamer (franka-wm) only: HJ reward tanh(l / scale) (paper: 1; < 1 sharpens small margins)")
    parser.add_argument("--imag-len", type=int, default=8, help="Imagined steps per episode (paper: T = 8)")
    parser.add_argument("--binarize-gripper", action="store_true",
                        help="Round the actor's gripper output to +-1 before the world model imagines it (as executed)")
    parser.add_argument("--epochs", type=int, default=None, help="Default: DreamerConfig.total_episodes")
    parser.add_argument("--step-per-epoch", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None, help="Default: DreamerConfig.gamma_pyhj (paper: 0.995)")
    parser.add_argument("--critic-lr", type=float, default=None, help="paper: 3e-4")
    parser.add_argument("--buffer-size", type=int, default=None, help="paper: 100000")
    parser.add_argument("--logdir", type=str, default=None, help="franka default: the rssm checkpoint's directory")
    args = parser.parse_args()
    config = DreamerConfig()
    config.no_gp = args.no_gp
    if args.epochs is not None:
        config.total_episodes = args.epochs
    if args.step_per_epoch is not None:
        config.step_per_epoch = args.step_per_epoch
    if args.gamma is not None:
        config.gamma_pyhj = args.gamma
    if args.critic_lr is not None:
        config.critic_lr = args.critic_lr
    if args.buffer_size is not None:
        config.buffer_size = args.buffer_size
    if args.task == "franka":
        exp_config = None
        config.task = "franka-dino-wm" if args.dino_wm else "franka-wm"
        config.rssm_ckpt_path = args.rssm_ckpt
        config.dino_wm = args.dino_wm
        # policies go to <logdir>/PyHJ/{gp,nogp}; default: the world model's directory
        config.logdir = args.logdir or (args.dino_wm or str(Path(args.rssm_ckpt).parent))
        config.dp_run_dir = args.dp_run_dir
        config.dataset_dirs = args.dataset_dirs
        config.episode_keep = args.episode_keep
        config.dp_prob = args.dp_prob
        config.dp_shift_prob = args.dp_shift_prob
        config.data_act_prob = args.data_act_prob
        config.imag_episode_len = args.imag_len
        config.binarize_gripper = args.binarize_gripper
        config.margin_scale = args.margin_scale
    else:
        exp_config = get_diffusion_config()
        config.size = exp_config.environment.image_size
        config.turnRate = exp_config.max_angular_velocity
    main(exp_config, config)
