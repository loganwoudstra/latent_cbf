"""
Waypoint-following expert for FrankaSkittlesEnv.

mode="safe":   grasp near the open end -> lifting tips the closed end down, candies stay in.
mode="unsafe": grasp near the closed end -> lifting swings the open end down and spills.
mode="random": grasp anywhere along the bag; the physics decides whether it spills.
mode="probe":  grasp anywhere along the bag, lift to a random low height at a random speed, hold for a random time,
               then abort: lower the bag back to the table and let go, or let go in the air. Covers the lead-up to
               spills (slow tilts that sometimes lose a few candies, sometimes none, sometimes all) and the
               set-down / release recoveries a safety filter produces, without running a filter.
mode="random_actions": random-action exploration (the "random actions" part of the paper's world-model data). With
               probability 0.85, first a scripted approach + grasp at a random point along the bag; then (or, with
               probability 0.15, from the first step, in free space) uniformly random translation / rotation actions,
               each held for 1-10 steps, with the gripper occasionally opening (and, once open, sometimes closing).
mode="drop_regrasp": the recoveries a safety filter forces on a closed-end grasp. Grasp (70% in the closed half),
               lift 1-10 cm (slow or fast, short or long hold), then let go: in the air, after lowering part way, or
               after setting the bag down. Once the bag settles (possibly shifted / rotated / tipped), approach it
               again, re-grasp at a random point (60% closed half), lift and hold or carry; half of the time let go
               in the air once more.
mode="redirect": a corrected closed-end grasp, as a teleoperator would make it. Approach the closed end like "unsafe",
               then abort: (20%) while descending, before the fingers close; (30%) after closing, without lifting;
               (50%) after a small 1-3 cm lift that is set back down. Open, back off upward, then (re-planned on the
               bag's current pose) move along the bag to the open end, grasp there and lift / carry like "safe".

With ``randomize=True`` every ``reset()`` samples a new grasp point, approach,
lift/carry path, speed, pauses and grasp yaw, so demos of the same mode differ.
Gaussian ``noise`` is added to every action on top of that.
"""

from typing import List, Tuple

import mujoco
import numpy as np


class ScriptedExpert:
    def __init__(self, env, mode: str = "safe", randomize: bool = True, noise: float = 0.05, rng=None):
        assert mode in ("safe", "unsafe", "random", "probe", "random_actions", "drop_regrasp", "redirect", "steer")
        self.env, self.mode = env, mode
        self.randomize = randomize
        self.noise = noise
        self.rng = rng or np.random.default_rng()

    def _sample(self, low, high, default):
        return self.rng.uniform(low, high) if self.randomize else default

    def reset(self) -> None:
        env = self.env
        l = env.bag_size[1]
        inset = self._sample(0.02, 0.06, 0.03)  # grasp distance from the chosen end
        if self.mode == "safe":
            end_y = -(l / 2 - inset)
        elif self.mode in ("unsafe", "redirect"):  # redirect: start like a closed-end grasp, corrected later
            end_y = l / 2 - inset
        else:  # random, probe, random_actions
            end_y = self.rng.uniform(-(l / 2 - 0.02), l / 2 - 0.02)
        self.grasp_y = end_y  # bag frame; open end is at -l/2

        grasp = env.bag_point(np.array([0.0, end_y, 0.0]))
        grasp[2] = self._sample(0.025, 0.035, 0.03)
        above = grasp + [0, 0, self._sample(0.08, 0.15, 0.12)]
        # approach from a slightly offset point so descents aren't perfectly vertical
        above[:2] += self.rng.uniform(-0.02, 0.02, 2) if self.randomize else 0.0

        lift = np.array([self._sample(-0.15, 0.05, -0.10), self._sample(-0.08, 0.08, 0.0),
                         self._sample(0.15, 0.30, 0.25)])
        carry = lift + (np.array([self.rng.uniform(-0.10, 0.10), self.rng.uniform(-0.15, 0.15),
                                  self.rng.uniform(-0.05, 0.05)]) if self.randomize else 0.0)

        # (target position, gripper closed?, steps to hold after reaching, speed scale)
        self.plan: List[Tuple[np.ndarray, bool, int, float]] = [
            (above, False, int(self._sample(0, 4, 0)), self._sample(0.6, 1.0, 1.0)),
            (grasp, False, int(self._sample(1, 6, 3)), self._sample(0.4, 0.8, 1.0)),
            (grasp, True, int(self._sample(5, 12, 8)), 1.0),
            (grasp + lift, True, int(self._sample(0, 6, 0)), self._sample(0.4, 1.0, 1.0)),
            (grasp + carry, True, int(self._sample(10, 20, 15)), self._sample(0.4, 1.0, 1.0)),
        ]
        if self.mode == "probe":
            r = self.rng.uniform
            up = grasp + np.array([r(-0.03, 0.03), r(-0.03, 0.03), r(0.02, 0.12)])
            self.plan = [
                (above, False, int(r(0, 4)), r(0.6, 1.0)),
                (grasp, False, int(r(1, 6)), r(0.4, 0.8)),
                (grasp, True, int(r(5, 12)), 1.0),
                (up, True, int(r(0, 30)), r(0.15, 1.0)),  # slow or fast lift, short or long hold
            ]
            if self.rng.random() < 0.5:  # set it back down, then let go
                self.plan += [(grasp + [0, 0, 0.005], True, int(r(0, 5)), r(0.3, 1.0)),
                              (grasp + [0, 0, 0.005], False, int(r(5, 15)), 1.0)]
            else:  # let go in the air
                self.plan += [(up, False, int(r(10, 20)), 1.0)]
        if self.mode == "drop_regrasp":
            self.plan = self._grasp_lift_release(first=True)
            self._phase = 1
        if self.mode == "redirect":
            r = self.rng.uniform
            u = self.rng.random()
            self.plan = [(above, False, int(r(0, 4)), r(0.6, 1.0))]
            if u < 0.2:  # abort during the descent
                self.plan += [(grasp + [0, 0, r(0.02, 0.06)], False, int(r(0, 4)), r(0.4, 0.8))]
            else:
                self.plan += [(grasp, False, int(r(1, 6)), r(0.4, 0.8)), (grasp, True, int(r(5, 12)), 1.0)]
                if u >= 0.5:  # small lift, then set it back down
                    self.plan += [(grasp + [r(-0.01, 0.01), r(-0.01, 0.01), r(0.01, 0.03)], True, int(r(0, 6)), r(0.2, 0.6)),
                                  (grasp + [0, 0, 0.005], True, int(r(0, 4)), r(0.3, 0.8))]
                else:
                    self.plan += [(grasp, True, int(r(0, 8)), 1.0)]
                self.plan += [(self.plan[-1][0], False, int(r(4, 10)), 1.0)]  # open
            self.plan += [(self.plan[-1][0] + [0, 0, r(0.03, 0.06)], False, int(r(0, 4)), r(0.5, 1.0))]  # back off up
            self._phase = 1
        if self.mode == "steer":
            self.plan = self._steer_plan(above, grasp)
        if self.mode == "random_actions":
            self.plan = self.plan[:3]  # approach, descend, close
            if self.rng.random() < 0.15:
                self.plan = []  # random actions from the start, in free space
            self._ra, self._ra_left = None, 0
            self._grip = 1.0 if self.plan else float(self.rng.choice([-1.0, 1.0]))
        yaw_offset = self._sample(-0.15, 0.15, 0.0)
        self.quat = self._grasp_quat(env.bag_yaw() + yaw_offset, env.target_quat)
        self.idx, self.hold = 0, 0

    def _open_end_plan(self):
        env, r = self.env, self.rng.uniform
        l = env.bag_size[1]
        self.grasp_y = y = -(l / 2 - r(0.02, 0.06))
        grasp = env.bag_point(np.array([0.0, y, 0.0]))
        grasp[2] = max(grasp[2], r(0.025, 0.035))
        slide = grasp.copy(); slide[2] = env.target_pos[2]  # along the bag at the current height
        lift = np.array([r(-0.15, 0.05), r(-0.08, 0.08), r(0.15, 0.30)])
        carry = lift + np.array([r(-0.10, 0.10), r(-0.15, 0.15), r(-0.05, 0.05)])
        return [(slide, False, int(r(0, 3)), r(0.5, 1.0)),
                (grasp, False, int(r(1, 6)), r(0.4, 0.8)),
                (grasp, True, int(r(5, 12)), 1.0),
                (grasp + lift, True, int(r(0, 6)), r(0.4, 1.0)),
                (grasp + carry, True, int(r(10, 20)), r(0.4, 1.0))]

    def _steer_plan(self, above, grasp):
        """World-model data for action sensitivity. The recent motion must not predict the next one, so in the
        situations steering matters (hand above the bag before a grasp, and holding the bag before the lift) the hand
        gets a new random velocity every 2-5 steps (along the bag up to +-1, vertical up to +-0.6, sometimes zero),
        kept inside a box above / around the bag. Then it grasps where it is and lifts (and carries)."""
        env, r = self.env, self.rng.uniform
        self._steer_box = dict(lim=env.bag_size[1] / 2 - 0.02, zlo=grasp[2] + 0.03, zhi=grasp[2] + 0.18)
        self._jig = [("free", int(self.rng.integers(15, 40)))]            # random velocities above the bag
        if self.rng.random() < 0.6:
            self._jig.append(("hold", int(self.rng.integers(5, 15))))     # small random motion while holding
        self._jig_seg, self._jig_v = 0, np.zeros(3)
        self._steer_grasp_z = grasp[2]
        return [(above, False, int(r(0, 3)), r(0.6, 1.0))]               # first get above the bag

    def _steer_step(self):
        """one random-velocity step (phase 'free': gripper open above the bag, 'hold': bag grasped, small motion)"""
        env, R = self.env, self.env.data.xmat[self.env.bag_body].reshape(3, 3)
        along = R[:, 1].copy(); along[2] = 0; along /= np.linalg.norm(along) + 1e-9
        phase, left = self._jig[0]
        if self._jig_seg <= 0:
            amp = (1.0, 0.6) if phase == "free" else (0.4, 0.3)
            v = np.array([self.rng.uniform(-amp[0], amp[0]), self.rng.uniform(-amp[1], amp[1])])
            if self.rng.random() < 0.15:
                v[:] = 0.0                                               # pause
            self._jig_v, self._jig_seg = v, int(self.rng.integers(2, 6))
        self._jig_seg -= 1
        b = self._steer_box
        y = float((env.target_pos - env.data.xpos[env.bag_body]) @ R[:, 1])
        if (y > b["lim"] and self._jig_v[0] > 0) or (y < -b["lim"] and self._jig_v[0] < 0):
            self._jig_v[0] *= -1                                         # bounce off the bag ends
        z = env.target_pos[2]
        zlo, zhi = (b["zlo"], b["zhi"]) if phase == "free" else (self._steer_grasp_z - 0.005, self._steer_grasp_z + 0.04)
        if (z > zhi and self._jig_v[1] > 0) or (z < zlo and self._jig_v[1] < 0):
            self._jig_v[1] *= -1
        a = np.zeros(7)
        a[:3] = along * self._jig_v[0] + np.array([0, 0, self._jig_v[1]])
        rotvec = np.zeros(3); mujoco.mju_subQuat(rotvec, self.quat, env.target_quat)
        cur = np.zeros(9); mujoco.mju_quat2Mat(cur, env.target_quat)
        a[3:6] = np.clip(cur.reshape(3, 3) @ rotvec / env.max_rot_step, -1, 1)
        a[6] = 1.0 if phase == "hold" else -1.0
        self._jig[0] = (phase, left - 1)
        if left - 1 <= 0:
            self._jig.pop(0); self._jig_seg = 0
            self._steer_next_plan(phase)
        if self.noise > 0:
            a[:6] += self.rng.normal(0, self.noise, 6)
        return np.clip(a, -1, 1)

    def _steer_next_plan(self, phase):
        """after a random-velocity phase: grasp right below (free), or lift and carry (hold)"""
        env, r = self.env, self.rng.uniform
        R = env.data.xmat[env.bag_body].reshape(3, 3)
        y = float(np.clip((env.target_pos - env.data.xpos[env.bag_body]) @ R[:, 1], -self._steer_box["lim"], self._steer_box["lim"]))
        self.grasp_y = y
        g = env.bag_point(np.array([0.0, y, 0.0])); g[2] = self._steer_grasp_z
        if phase == "free":
            self.plan = [(g, False, int(r(1, 4)), r(0.3, 1.0)), (g, True, int(r(5, 10)), 1.0)]
            if not self._jig:                                            # no holding phase: lift right away
                self.plan += self._steer_lift(g)
        else:
            self.plan = self._steer_lift(env.target_pos.copy())
        self.idx, self.hold = 0, 0

    def _steer_lift(self, g):
        r = self.rng.uniform
        lift = g + np.array([r(-0.10, 0.05), r(-0.06, 0.06), r(0.08, 0.25)])
        carry = lift + np.array([r(-0.08, 0.08), r(-0.10, 0.10), r(-0.04, 0.04)])
        return [(lift, True, int(r(0, 6)), r(0.3, 1.0)), (carry, True, int(r(5, 15)), r(0.3, 1.0))]

    def _closed_biased_y(self, p_closed):
        l = self.env.bag_size[1]
        if self.rng.random() < p_closed:
            return self.rng.uniform(0.0, l / 2 - 0.02)
        return self.rng.uniform(-(l / 2 - 0.02), l / 2 - 0.02)

    def _grasp_lift_release(self, first: bool):
        """approach -> grasp (closed-half biased) -> lift 1-10 cm -> hold -> release (air / part-way / set down);
        on the re-grasp: lift then hold / carry, half of the time released in the air."""
        env, r = self.env, self.rng.uniform
        self.grasp_y = y = self._closed_biased_y(0.7 if first else 0.6)
        grasp = env.bag_point(np.array([0.0, y, 0.0]))
        grasp[2] = max(grasp[2], r(0.025, 0.035))  # a tipped bag sits higher
        above = grasp + [r(-0.02, 0.02), r(-0.02, 0.02), r(0.08, 0.15)]
        # first lift: mostly short and low (a filter lets go as the lift starts), re-lift: up to 10 cm, longer holds
        up = grasp + np.array([r(-0.03, 0.03), r(-0.03, 0.03), r(0.01, 0.07) if first else r(0.01, 0.10)])
        plan = [(above, False, int(r(0, 4)), r(0.6, 1.0)),
                (grasp, False, int(r(1, 6)), r(0.4, 0.8)),
                (grasp, True, int(r(5, 12)), 1.0),
                (up, True, int(r(0, 8) if first else r(0, 25)), r(0.15, 1.0))]
        u = self.rng.random()
        if not first and u < 0.5:  # keep it: hold or carry on
            carry = up + np.array([r(-0.10, 0.10), r(-0.10, 0.10), r(0.0, 0.15)])
            plan += [(carry, True, int(r(5, 30)), r(0.3, 1.0))]
        elif u < (0.45 if first else 0.75):  # let go in the air
            plan += [(up, False, int(r(8, 15)), 1.0)]
        elif u < (0.75 if first else 0.88):  # lower part way, let go 1-3 cm above the table
            mid = up.copy(); mid[2] = grasp[2] + r(0.01, 0.03)
            plan += [(mid, True, int(r(0, 4)), r(0.3, 1.0)), (mid, False, int(r(8, 15)), 1.0)]
        else:  # set it down, then let go
            plan += [(grasp + [0, 0, 0.005], True, int(r(0, 5)), r(0.3, 1.0)),
                     (grasp + [0, 0, 0.005], False, int(r(5, 12)), 1.0)]
        retreat = plan[-1][0] + [0, 0, r(0.04, 0.10)]
        if first:
            plan += [(retreat, False, int(r(3, 12)), r(0.5, 1.0))]  # back off while the bag settles
        return plan

    @staticmethod
    def _grasp_quat(bag_yaw: float, current_quat: np.ndarray) -> np.ndarray:
        """Hand z down, finger axis (hand y) across the bag width so the fingers pinch the side walls."""
        # the gripper is symmetric: of the two finger directions, take the one closer to the current hand
        best, best_dot = None, -1.0
        for yaw in (bag_yaw, bag_yaw + np.pi):
            y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            z = np.array([0.0, 0.0, -1.0])
            rot = np.stack([np.cross(y, z), y, z], axis=1)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, rot.flatten())
            dot = abs(np.dot(q, current_quat))
            if dot > best_dot:
                best, best_dot = q, dot
        return best

    @property
    def done(self) -> bool:
        return self.idx >= len(self.plan) and not (self.mode == "steer" and self._jig)

    def _random_action(self) -> np.ndarray:
        if self._ra_left <= 0:
            if self._grip > 0:  # closed: open with small probability per segment
                self._grip = -1.0 if self.rng.random() < 0.08 else 1.0
            else:  # open: sometimes close again
                self._grip = 1.0 if self.rng.random() < 0.3 else -1.0
            self._ra = np.concatenate([self.rng.uniform(-1, 1, 6), [self._grip]])
            self._ra_left = int(self.rng.integers(1, 11))
        self._ra_left -= 1
        return self._ra.copy()

    def act(self) -> np.ndarray:
        env = self.env
        if self.mode == "drop_regrasp" and self.done and self._phase == 1:
            self._phase = 2  # the bag has settled: plan the re-grasp on its current pose
            self.plan = self._grasp_lift_release(first=False)
            self.quat = self._grasp_quat(env.bag_yaw() + self.rng.uniform(-0.15, 0.15), env.target_quat)
            self.idx, self.hold = 0, 0
        if self.mode == "redirect" and self.done and self._phase == 1:
            self._phase = 2  # move along the bag to the open end (bag's current pose), grasp, lift like "safe"
            self.plan = self._open_end_plan()
            self.quat = self._grasp_quat(env.bag_yaw() + self.rng.uniform(-0.15, 0.15), env.target_quat)
            self.idx, self.hold = 0, 0
        if self.mode == "random_actions" and self.done:
            return self._random_action()
        if self.mode == "steer" and self._jig and self.idx >= len(self.plan):
            return self._steer_step()
        target, close, hold_steps, speed = self.plan[min(self.idx, len(self.plan) - 1)]
        dpos = target - env.target_pos
        rotvec = np.zeros(3)
        mujoco.mju_subQuat(rotvec, self.quat, env.target_quat)
        cur = np.zeros(9)
        mujoco.mju_quat2Mat(cur, env.target_quat)
        rotvec = cur.reshape(3, 3) @ rotvec

        action = np.zeros(7)
        action[:3] = np.clip(dpos / env.max_pos_step, -speed, speed)
        action[3:6] = np.clip(rotvec / env.max_rot_step, -1, 1)
        action[6] = 1.0 if close else -1.0
        if self.noise > 0:
            action[:6] += self.rng.normal(0, self.noise, 6)

        # arrival tolerance grows with the noise, otherwise noisy steps keep jumping past it
        pos_tol = max(0.004, 2 * self.noise * env.max_pos_step)
        rot_tol = max(0.03, 2 * self.noise * env.max_rot_step)
        if not self.done and np.linalg.norm(dpos) < pos_tol and np.linalg.norm(rotvec) < rot_tol:
            self.hold += 1
            if self.hold > hold_steps:
                self.idx, self.hold = self.idx + 1, 0
        return np.clip(action, -1, 1)
