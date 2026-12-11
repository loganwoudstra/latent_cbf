#!/usr/bin/env python3
"""
Interactive teleop demo: drive the MuJoCo Franka Skittles sim from a browser (gamepad or keyboard) with the latent CBF
safety filter in the loop, toggle the filter, and reset the scene.

Everything (sim, DINO-WM filter, web server) runs on the GPU machine; the browser only reads the controller
(Gamepad API) and shows the camera stream + a live V / Q / CBF-bound plot. Stdlib HTTP server, no extra packages.

  # on the GPU machine, from the repo root:
  python src/latent_cbf/scripts/teleop_filter_server.py            # serves http://localhost:8000
  # on the laptop (VS Code Remote forwards the port by itself; otherwise):
  ssh -L 8000:localhost:8000 cim-hawaii      then open http://localhost:8000

The operator's command is the nominal action a_nom, or, with the policy toggle on, the diffusion policy's action (the
controller is then ignored except for resets, the filter toggle and the policy toggle). With the filter on, the executed
action is the CBF (or least-restrictive) filtered action; with it off, a_nom is executed but V and Q(z, a_nom) are still
computed, so the plot shows what the filter would have done.

Imagination preview (separate thread, a few Hz, does not slow the control loop): from the last 3 real frames, the DINO-WM
imagines the next --imag-h steps either holding the operator's current command or following pi_safe, and the
visualisation-only token decoder (scripts/dino3_decoder_train.py) turns the imagined DINOv3 tokens back into front /
wrist images; each frame is labelled with the margin l and the value V the filter would see there. The decoder is
only for display; the filter never uses it (nor the imagination: the CBF only scores (z, a) with the critic).

Controls (gamepad, standard mapping / keyboard):
  left stick / WASD      move in the horizontal plane (left / right mirrored by default; flip boxes on the page)
  right stick Y / R F    up / down
  right stick X / Q E    rotate about the vertical axis
  R2 / Space             toggle gripper (open / closed)
  B / G                  toggle the safety filter
  A / O                  toggle the diffusion policy (drives the robot; stick / gripper / pause input is ignored)
  X / 1                  reset with the open hand above the CLOSED end (IC1: lifting there spills)
  Y / 2                  reset with the open hand above the OPEN end (IC2: safe to lift)
  Start / 3              reset with the hand free (IC3)
  Back / P               pause / resume the sim
"""

import argparse
import json
import os
import pathlib
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch
from PIL import Image

from franka_skittles.franka_skittles_env import FrankaSkittlesEnv
from franka_skittles.safety_filter import DinoSafetyFilter

REPO = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_WM = REPO / "data" / "dino_wm" / "run20_patchmin_s3"  # fixed-physics model (2026-12-01); old: run10_patchmin_s3
DEFAULT_DP = REPO / "data" / "diffusion" / "franka_il_stiff"   # the nominal policy run20 was evaluated with (30-candy bag)
EVENT_DIR = REPO / "logs" / "teleop_events"
INITS = {"above_closed": "IC1: above the closed end", "above_open": "IC2: above the open end", "free": "IC3: hand free"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1", help="bind address (localhost: reach it through an ssh / VS Code tunnel)")
    p.add_argument("--dino-wm", type=pathlib.Path, default=DEFAULT_WM, help="dino3_wm_train.py run dir")
    p.add_argument("--hj-policy", type=pathlib.Path, default=None, help="default: <dino-wm>/PyHJ/gp/epoch_id_17/policy.pth")
    p.add_argument("--mode", choices=["cbf", "lr"], default="cbf", help="filter used when the filter is on")
    p.add_argument("--alpha", type=float, default=0.85)
    p.add_argument("--eps", type=float, default=0.05, help="CBF value margin")
    p.add_argument("--lr-eps", type=float, default=0.3, help="least-restrictive threshold (Q(a_nom) < eps -> pi_safe)")
    p.add_argument("--n-interp", type=int, default=400)
    p.add_argument("--hz", type=float, default=20.0, help="control rate (the sim's control_dt is 50 ms)")
    p.add_argument("--display-size", type=int, default=384, help="side of each rendered camera view in the stream")
    p.add_argument("--seed", type=int, default=7000, help="first reset seed (incremented on every reset)")
    p.add_argument("--init", choices=list(INITS), default="above_closed")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dp-run-dir", type=pathlib.Path, default=DEFAULT_DP, help="diffusion policy run dir ('' = no policy toggle)")
    p.add_argument("--dp-exec", type=int, default=8, help="policy actions executed per query (eval default)")
    p.add_argument("--leash", type=float, default=0.0,
                   help="max distance (m) the IK target may lead the hand; 0 = off (env default). Without it, pushing "
                        "against the bag lets the target run away and the position-controlled arm drives the fingers "
                        "through the 5 mm walls (logs/teleop_events). Demo only: the env / training data are unchanged")
    i = p.add_argument_group("imagination preview")
    i.add_argument("--decoder", type=pathlib.Path, default=REPO / "data" / "dino_wm" / "decoder" / "decoder.pt",
                   help="dino3_decoder_train.py checkpoint (display only); missing -> no preview")
    i.add_argument("--imag-h", type=int, default=8, help="imagined steps (8 = the HJ imagination horizon)")
    i.add_argument("--imag-every", type=int, default=4, help="show every n-th imagined frame")
    i.add_argument("--imag-hz", type=float, default=4.0, help="preview refresh rate (upper bound)")
    i.add_argument("--imag-size", type=int, default=176, help="side of each decoded view in the preview strip")
    return p.parse_args()


class Demo:
    """Owns the env and the filter; everything touching MuJoCo / torch runs in the sim thread (run())."""

    def __init__(self, args):
        self.args = args
        hj = args.hj_policy or args.dino_wm / "PyHJ" / "gp" / "epoch_id_17" / "policy.pth"
        print(f"loading DINO-WM {args.dino_wm}\n  value {hj}", flush=True)
        self.sf = DinoSafetyFilter(args.dino_wm, hj, mode="log", alpha=args.alpha, eps=args.eps,
                                   n_interp=args.n_interp, device=args.device)
        # the physics the run20 models were trained on: stiff contacts, 30 candies in the closed half, no bounce
        # (the env defaults changed to a fuller, bouncier bag on 2026-12-02)
        self.env = FrankaSkittlesEnv(image_size=128, max_episode_steps=10 ** 9, wm_image_size=self.sf.enc.src_size,
                                     stiff_contacts=True, n_candies=30, candy_fill_to=0.2, candy_damping=1.0)
        s = args.display_size
        self.disp = mujoco.Renderer(self.env.model, s, s)
        self.lock = threading.Lock()
        self.frame_cond = threading.Condition()
        self.jpeg, self.frame_id = b"", 0
        # operator input (written by HTTP threads)
        self.cmd = dict(move=[0.0, 0.0, 0.0, 0.0], grip=False, speed=0.6)
        self.cmd_time = 0.0
        self.events = deque()
        # settings / status
        self.filter_on, self.mode, self.paused = True, args.mode, False
        # diffusion policy toggle: while on, the policy's action is a_nom and operator moves / gripper are ignored
        self.policy_on, self.dp, self.grip_sync = False, None, 0
        if str(args.dp_run_dir) and args.dp_run_dir.exists():
            from franka_skittles.diffusion_policy import FrankaDiffusionPolicy
            self.dp = FrankaDiffusionPolicy(args.dp_run_dir, None, device=args.device, exec_horizon=args.dp_exec)
            print(f"  diffusion policy {self.dp.checkpoint} (chunk {self.dp.ac_chunk}, executing {self.dp.exec_horizon})", flush=True)
        self.seed, self.init = args.seed, args.init
        self.history = deque(maxlen=400)
        self.status = {}
        self.step_idx, self.spilled, self.n_spilled = 0, False, 0
        # imagination preview: context of the last 3 real frames (tok, prop, executed action), written by the sim thread
        self.ctx, self.ctx_nom = deque(maxlen=3), None
        self.imag_on, self.imag_mode, self.imag_status = True, "command", {}
        self.imag_cond = threading.Condition()
        self.imag_jpeg, self.imag_id = b"", 0
        self.decoder = None
        if args.decoder.exists():
            from dino3_decoder_train import TokenDecoder
            self.decoder = TokenDecoder().to(args.device)
            self.decoder.load_state_dict(torch.load(args.decoder, map_location=args.device)["model"])
            self.decoder.eval()
        else:
            print(f"no decoder at {args.decoder}: imagination preview disabled", flush=True)
        # escape watchdog: every physics substep, candies that leave the cavity through a face other than the open end
        # (the walls should make that impossible); the last ~20 s of sim state is saved for replay when it happens
        self.trace = deque(maxlen=400)
        self._tracked, self._escapes, self.escape_log = None, [], []
        self.substep = 0
        orig, env = mujoco.mj_step, self.env

        def mj_step_watch(m, d, *a):
            orig(m, d, *a)
            if m is env.model:
                self._watch()
        mujoco.mj_step = mj_step_watch  # franka_skittles_env calls mujoco.mj_step through the module
        self.reset(self.init)

    # ------------------------------------------------------------------ sim side
    def reset(self, init):
        from eval_franka_il import pregrasp
        self._tracked = None  # no escape checks while the scene is rebuilt
        self.init, self.seed = init, self.seed + 1
        self.obs, info = self.env.reset(seed=self.seed)
        if init != "free":
            self.obs, info = pregrasp(self.env, init, self.seed, centered=True)
        self.table_z = info["bag_pos"][2]
        self.sf.reset()
        self.history.clear()
        self.trace.clear(); self._escapes = []
        self._escapes = []
        with self.lock:
            self.ctx.clear(); self.ctx_nom = None
        self.step_idx, self.spilled, self.n_spilled = 0, False, 0
        if self.dp is not None:
            self.dp.reset()
        with self.lock:
            self.cmd["grip"] = False
            self.grip_sync += 1  # the page adopts grip_cmd when this changes
        self.reset_count = getattr(self, "reset_count", 0) + 1
        self._tracked = self._inside()
        self._publish_frame()

    def _inside(self):
        cav = self.env.bag_size / 2 - self.env.wall
        return np.all(np.abs(self.env.candies_in_bag_frame()) <= cav + 0.0005, 1)

    def _watch(self):
        self.substep += 1
        if self._tracked is None:
            return
        env = self.env
        loc = env.candies_in_bag_frame()
        half = env.bag_size / 2
        out = np.any(np.abs(loc) > half + 0.0005, 1)
        for i in np.flatnonzero(self._tracked & out):
            x, y, z = loc[i] / half
            if y < -1:
                continue  # through the open end: a normal spill
            face = "closed end" if y > 1 else ("side wall" if abs(x) > 1 else "top/bottom wall")
            dof = env.model.jnt_dofadr[env.model.joint(f"candy{i}_free").id]
            self._escapes.append(dict(candy=int(i), face=face, step=self.step_idx, substep=self.substep,
                                      loc=[float(v) for v in loc[i]], speed=float(np.linalg.norm(env.data.qvel[dof:dof + 3])),
                                      bag_speed=float(np.linalg.norm(env.data.cvel[env.bag_body][3:]))))
        self._tracked &= ~out
        self._tracked |= np.all(np.abs(loc) <= half - env.wall + 0.0005, 1)  # candies that came back in count again

    def _save_escape(self, events):
        EVENT_DIR.mkdir(parents=True, exist_ok=True)
        path = EVENT_DIR / f"escape_seed{self.seed}_{self.init}_step{self.step_idx}_{time.strftime('%Y%m%d-%H%M%S')}.npz"
        T = list(self.trace)
        np.savez_compressed(path, step=np.array([r[0] for r in T]), qpos=np.stack([r[1] for r in T]),
                            qvel=np.stack([r[2] for r in T]), ctrl=np.stack([r[3] for r in T]),
                            target_pos=np.stack([r[4] for r in T]), target_quat=np.stack([r[5] for r in T]),
                            action=np.stack([r[6] for r in T]), events=json.dumps(events), seed=self.seed, init=self.init)
        print(f"ESCAPE through a wall: {events} -> {path}", flush=True)
        return path

    def _plane_axes(self):
        """Horizontal 'right' and 'forward' directions of the front camera (stick input is camera-relative)."""
        cid = self.env.model.camera("front").id
        R = self.env.data.cam_xmat[cid].reshape(3, 3)
        right, fwd = R[:, 0].copy(), -R[:, 2].copy()
        right[2] = fwd[2] = 0
        return right / np.linalg.norm(right), fwd / np.linalg.norm(fwd)

    def nominal_action(self):
        if self.policy_on and self.dp is not None:
            with torch.no_grad():
                return np.clip(np.asarray(self.dp.act(self.obs), np.float32), -1, 1)
        with self.lock:
            stale = time.time() - self.cmd_time > 0.5  # browser gone / tab hidden: stop moving
            mx, my, mz, myaw = (0.0, 0.0, 0.0, 0.0) if stale else self.cmd["move"]
            grip, speed = self.cmd["grip"], self.cmd["speed"]
        right, fwd = self._plane_axes()
        a = np.zeros(7, np.float32)
        a[:3] = speed * (mx * right + my * fwd + mz * np.array([0, 0, 1.0]))
        a[5] = 0.6 * myaw
        a[6] = 1.0 if grip else -1.0
        return np.clip(a, -1, 1)

    def _render_views(self):
        views = []
        for cam in ("front", "wrist"):
            self.disp.update_scene(self.env.data, camera=cam)
            views.append(self.disp.render())
        return np.concatenate(views, 1)

    def _publish_frame(self):
        buf = BytesIO()
        Image.fromarray(self._render_views()).save(buf, format="JPEG", quality=80)
        with self.frame_cond:
            self.jpeg, self.frame_id = buf.getvalue(), self.frame_id + 1
            self.frame_cond.notify_all()

    def step(self):
        a_nom = self.nominal_action()
        t0 = time.perf_counter()
        sf = self.sf
        sf.mode = self.mode if self.filter_on else "log"
        sf.eps = self.args.lr_eps if sf.mode == "lr" else self.args.eps
        with torch.no_grad():
            sf.observe(self.obs)
            a = sf.filter(a_nom)
            margin = sf.margin()
        st = sf.last
        with self.lock:  # context for the imagination thread (new tensors every step, so no copies needed)
            norm = sf.normalizer
            self.ctx.append((sf._tok, sf._prop, torch.as_tensor(norm.normalize(a), device=self.args.device)[None]))
            self.ctx_nom = torch.as_tensor(norm.normalize(a_nom), device=self.args.device)[None]
        filt_ms = 1000 * (time.perf_counter() - t0)
        # would the CBF have intervened? (for the plot when the filter is off)
        bound = self.args.alpha * (st.v - self.args.eps) + self.args.eps
        would = bool(st.q_nom < bound) if sf.mode in ("log", "cbf") else bool(st.q_nom < sf.eps)
        if self.args.leash > 0:  # keep the IK target within --leash of the hand (after this step's increment)
            env = self.env
            tcp = env.data.site_xpos[env.tcp_site].copy()
            gap = env.target_pos + a[:3] * env.max_pos_step - tcp
            n = float(np.linalg.norm(gap))
            if n > self.args.leash:
                env.target_pos = tcp + gap * (self.args.leash / n) - a[:3] * env.max_pos_step
        d = self.env.data  # state before the step, so a saved trace can be replayed into the event
        self.trace.append((self.step_idx, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), self.env.target_pos.copy(),
                           self.env.target_quat.copy(), np.asarray(a, np.float64).copy()))
        n_esc = len(self._escapes)
        self.obs, _, _, _, info = self.env.step(a)
        if len(self._escapes) > n_esc:
            new = self._escapes[n_esc:]
            path = self._save_escape(new)
            self.escape_log.append(f"step {self.step_idx}: {len(new)} candy through the {new[0]['face']} -> {path.name}")
        self.step_idx += 1
        self.n_spilled = int(info["n_spilled"])
        self.spilled = self.spilled or bool(info["failure"])
        bag_up = float(info["bag_pos"][2] - self.table_z)
        R = self.env.data.xmat[self.env.bag_body].reshape(3, 3)
        tcp_y = float(((self.env.data.site_xpos[self.env.tcp_site] - self.env.data.xpos[self.env.bag_body]) @ R)[1])
        self._publish_frame()
        right, fwd = self._plane_axes()
        cam = lambda v: [float(v[:3] @ right), float(v[:3] @ fwd), float(v[2])]  # (right, forward, up), as on the stick
        rec = dict(t=self.step_idx, v=st.v, q=st.q_nom, bound=bound, margin=margin, interv=bool(st.intervened),
                   would=would, spill=self.spilled, on=self.filter_on, policy=self.policy_on)
        with self.lock:
            self.history.append(rec)
            self.status = dict(rec, filt_ms=filt_ms, bag_up=bag_up, n_spilled=self.n_spilled, tcp_bag_y=tcp_y,
                               a_nom=[float(x) for x in a_nom], a_exec=[float(x) for x in a],
                               nom_cam=cam(a_nom), exec_cam=cam(a), grip_nom=bool(a_nom[6] > 0),
                               grip_exec=bool(a[6] > 0), fallback=bool(st.fallback),
                               escapes=self.escape_log[-3:])

    def handle_events(self):
        while True:
            with self.lock:
                if not self.events:
                    return
                ev = self.events.popleft()
            kind = ev.get("type")
            if kind == "reset":
                self.reset(ev.get("init") if ev.get("init") in INITS else self.init)
            elif kind == "filter":
                self.filter_on = bool(ev["on"]) if "on" in ev else not self.filter_on
            elif kind == "policy" and self.dp is not None:
                on = bool(ev["on"]) if "on" in ev else not self.policy_on
                if on and not self.policy_on:
                    self.dp.reset()  # fresh action chunk from the current observation
                elif self.policy_on and not on:  # hand back holding whatever the robot was holding
                    with self.lock:
                        self.cmd["grip"] = bool(self.status.get("grip_exec", False)); self.cmd["move"] = [0.0] * 4
                        self.grip_sync += 1
                self.policy_on = on
            elif kind == "mode" and ev.get("mode") in ("cbf", "lr"):
                self.mode = ev["mode"]
            elif kind == "alpha":
                self.args.alpha = float(np.clip(float(ev["value"]), 0.0, 1.0)); self.sf.alpha = self.args.alpha
            elif self.policy_on and kind in ("imag", "pause"):
                pass  # controller input other than resets / filter / policy is ignored while the policy drives
            elif kind == "imag":
                self.imag_on = bool(ev["on"]) if "on" in ev else not self.imag_on
            elif kind == "imag_mode" and ev.get("mode") in ("command", "safe"):
                self.imag_mode = ev["mode"]
            elif kind == "pause":
                self.paused = bool(ev["on"]) if "on" in ev else not self.paused

    def run(self):
        dt = 1.0 / self.args.hz
        next_t = time.perf_counter()
        while True:
            try:
                self.handle_events()
                if not self.paused:
                    self.step()
            except Exception as e:  # keep the server alive; show the error in the page
                import traceback; traceback.print_exc()
                with self.lock:
                    self.status["error"] = repr(e)
                time.sleep(0.5)
            next_t += dt
            slack = next_t - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
            else:
                next_t = time.perf_counter()  # running slower than real time: don't try to catch up

    # ------------------------------------------------------------------ imagination thread
    @torch.no_grad()
    def imagine(self, ctx, a_cmd, mode):
        """Roll the DINO-WM forward imag_h steps from the real context. Returns decoded frames (n, 2, 3, 128, 128),
        their step offsets, and l / V for every imagined frame (index 0 = now, the real frame)."""
        from franka_skittles.dino_wm import hj_obs_and_margin
        wm, pol, H = self.sf.wm, self.sf.policy, self.args.imag_h
        tokw = torch.cat([c[0] for c in ctx])[None]              # (1, h, 256, 768) real frames
        propw = torch.cat([c[1] for c in ctx])[None].float()      # (1, h, 8) normalised proprio
        actp = [c[2] for c in ctx[:-1]]                           # actions executed at the earlier context frames
        toks, props = [tokw[:, -1]], [propw[:, -1]]
        prev_prop = propw[:, -2] if propw.shape[1] > 1 else propw[:, -1]
        feats, ls = [], []
        for k in range(H + 1):
            f, l = hj_obs_and_margin(wm, toks[-1], props[-1], prev_prop if k == 0 else props[-2])
            feats.append(f); ls.append(l)
            if k == H:
                break
            a_k = pol.actor_old(f)[0].float() if mode == "safe" else a_cmd.float()
            actw = torch.cat(actp + [a_k])[None]                  # (1, h, 7): last entry = action at the newest frame
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t_, p_ = wm.step(tokw, propw, actw)
            tokw = torch.cat([tokw, t_[:, None].to(tokw.dtype)], 1)[:, -wm.hist:]
            propw = torch.cat([propw, p_[:, None].float()], 1)[:, -wm.hist:]
            actp = (actp + [a_k])[-(tokw.shape[1] - 1):] if tokw.shape[1] > 1 else []
            toks.append(t_.to(tokw.dtype)); props.append(p_.float())
        feat = torch.cat(feats)
        V = pol.critic_old(feat, pol.actor_old(feat)[0]).squeeze(-1)
        show = list(range(0, H + 1, self.args.imag_every))
        if show[-1] != H:
            show.append(H)
        dec = self.decoder(torch.cat([toks[i] for i in show])).float().cpu().numpy()
        return dec, show, torch.cat(ls).float().cpu().numpy(), V.float().cpu().numpy()

    def _imag_strip(self, dec, show, l, V):
        from PIL import ImageDraw, ImageFont
        s, head, gap = self.args.imag_size, 50, 4
        W = len(show) * s + (len(show) - 1) * gap
        img = Image.new("RGB", (W, head + 2 * s + gap), (17, 20, 24))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default(size=19)
        except TypeError:
            font = ImageFont.load_default()
        for j, i in enumerate(show):
            x = j * (s + gap)
            for c in (0, 1):
                im = np.clip(dec[j, c].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
                img.paste(Image.fromarray(im).resize((s, s), Image.BILINEAR), (x, head + c * (s + gap)))
            bad = l[i] < 0
            draw.text((x + 4, 2), "now (decoded)" if i == 0 else f"t+{i}", fill=(230, 233, 238), font=font)
            draw.text((x + 4, 25), f"l {l[i]:+.2f}  V {V[i]:+.2f}", fill=(255, 93, 93) if bad else (125, 220, 139), font=font)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=82)
        return buf.getvalue()

    def imagine_loop(self):
        while True:
            t0 = time.perf_counter()
            with self.lock:
                ctx, a_cmd, mode = list(self.ctx), self.ctx_nom, self.imag_mode
                on = self.imag_on and self.decoder is not None and not self.paused
            if on and ctx and a_cmd is not None:
                try:
                    dec, show, l, V = self.imagine(ctx, a_cmd, mode)
                    jpg = self._imag_strip(dec, show, l, V)
                    ms = 1000 * (time.perf_counter() - t0)
                    neg = np.flatnonzero(l[1:] < 0)
                    with self.lock:
                        self.imag_status = dict(l=[float(x) for x in l], v=[float(x) for x in V], ms=ms, mode=mode,
                                                first_neg=int(neg[0]) + 1 if len(neg) else None,
                                                min_l=float(l[1:].min()), min_v=float(V[1:].min()))
                    with self.imag_cond:
                        self.imag_jpeg, self.imag_id = jpg, self.imag_id + 1
                        self.imag_cond.notify_all()
                except Exception as e:
                    import traceback; traceback.print_exc()
                    with self.lock:
                        self.imag_status = dict(error=repr(e))
                    time.sleep(1.0)
            slack = 1.0 / self.args.imag_hz - (time.perf_counter() - t0)
            time.sleep(max(slack, 0.02))

    def snapshot(self):
        with self.lock:
            return dict(status=dict(self.status), history=list(self.history), filter_on=self.filter_on, mode=self.mode,
                        alpha=self.args.alpha, eps=self.args.eps, lr_eps=self.args.lr_eps, paused=self.paused,
                        seed=self.seed, init=self.init, init_label=INITS[self.init], grip_cmd=self.cmd["grip"],
                        reset_count=self.reset_count, wm=self.args.dino_wm.name, imag=dict(self.imag_status),
                        imag_on=self.imag_on, imag_mode=self.imag_mode, imag_available=self.decoder is not None,
                        imag_h=self.args.imag_h, policy_on=self.policy_on, policy_available=self.dp is not None,
                        policy_name=self.args.dp_run_dir.name if self.dp is not None else None, grip_sync=self.grip_sync)


def make_handler(demo):
    page_path = pathlib.Path(__file__).resolve().parent / "teleop_filter_page.html"  # re-read per request: edit + reload

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page_path.read_bytes(), "text/html; charset=utf-8")
            elif self.path.startswith("/state"):
                self._send(200, json.dumps(_finite(demo.snapshot())).encode(), "application/json")
            elif self.path.startswith("/stream.mjpg"):
                self._mjpeg(demo.frame_cond, lambda: (demo.jpeg, demo.frame_id))
            elif self.path.startswith("/imagine.mjpg"):
                self._mjpeg(demo.imag_cond, lambda: (demo.imag_jpeg, demo.imag_id))
            else:
                self._send(404, b"not found", "text/plain")

        def _mjpeg(self, cond, get):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            try:
                while True:
                    with cond:
                        cond.wait_for(lambda: get()[1] != last, timeout=1.0)
                        jpg, last = get()
                    if not jpg:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                msg = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, b"bad json", "text/plain")
            if self.path == "/cmd":
                with demo.lock:
                    demo.cmd_time = time.time()
                    if demo.policy_on:  # the policy drives: ignore operator moves / gripper
                        return self._send(200, b"{}", "application/json")
                    mv = [float(np.clip(float(x), -1, 1)) for x in msg.get("move", [0, 0, 0, 0])][:4]
                    demo.cmd["move"] = mv + [0.0] * (4 - len(mv))
                    if "grip" in msg:
                        demo.cmd["grip"] = bool(msg["grip"])
                    if "speed" in msg:
                        demo.cmd["speed"] = float(np.clip(float(msg["speed"]), 0.05, 1.0))
                    demo.cmd_time = time.time()
            elif self.path == "/event":
                with demo.lock:
                    demo.events.append(msg)
            else:
                return self._send(404, b"not found", "text/plain")
            self._send(200, b"{}", "application/json")

    return Handler


def _finite(x):
    """JSON without NaN / inf (the browser's JSON.parse rejects them)."""
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return _finite(x.item())
    return x


def main():
    args = parse_args()
    # MuJoCo's EGL context belongs to the thread that creates it: build the env (and filter) in the sim thread
    box, ready = {}, threading.Event()

    def sim():
        try:
            box["demo"] = Demo(args)
        finally:
            ready.set()
        box["demo"].run()

    threading.Thread(target=sim, daemon=True).start()
    ready.wait()
    if "demo" not in box:
        sys.exit("failed to build the demo (see the traceback above)")
    demo = box["demo"]
    threading.Thread(target=demo.imagine_loop, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(demo))
    srv.daemon_threads = True
    print(f"teleop demo on http://{args.host}:{args.port}  (filter {args.mode}, alpha {args.alpha}, eps {args.eps})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
