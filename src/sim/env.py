"""Gymnasium environment: perform lateral raises from ANY starting arm pose.

The agent drives the two PD servos in arm.xml. Each control step (50 Hz) it outputs
a in [-1, 1]^2 and the servo targets become  q + a * DELTA_MAX  (radians). Holding the
arm up against gravity just means learning a small steady offset.

Reward = how closely the arm follows the mean good rep at the current phase.
Episodes start from random poses and velocities (and sometimes right on the rep). The phase at
reset is the closest point on the rep (Reference.phase_of), then advances at the rep tempo.
The policy therefore has to *catch up* to the rep from wherever it starts, with no generator at run time.

Randomised per episode: start pose/velocity, rep tempo (0.8-1.25x), arm mass (0.8-1.25x).
Joint order everywhere is [shoulder_plane, shoulder_abd] (= servo order).
"""
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from frames import direction_from_angles
from reference import Reference

SHOULDER = np.array([0.0, -0.25, 1.45])
ARM_LEN = 0.57
DT = 0.02            # control period (s)
DELTA_MAX = 0.3      # rad: max servo-target offset from the current angle per step
D2R = np.pi / 180.0


class LateralRaiseEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, npz="data/processed/reps.npz", xml="arm.xml", episode_s=10.0,
                 randomize=True, render_mode=None, ref=None,
                 speed_limit_deg_s=None, speed_penalty=0.0):
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        self.ref = ref if ref is not None else Reference.from_npz(npz)
        self.randomize = randomize
        # Optional: penalise joint speed above a limit so catch-up motion stays human-like.
        self.speed_limit = speed_limit_deg_s
        self.speed_penalty = float(speed_penalty)
        self.render_mode = render_mode
        self._renderer = None
        self.max_steps = int(episode_s / DT)
        self.n_sub = int(round(DT / self.model.opt.timestep))

        jp, ja = self.model.joint("shoulder_plane"), self.model.joint("shoulder_abd")
        self.qadr = [jp.qposadr[0], ja.qposadr[0]]
        self.vadr = [jp.dofadr[0], ja.dofadr[0]]
        self.ctrl_lo = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_hi = self.model.actuator_ctrlrange[:, 1].copy()

        self._arm_id = self.model.body("arm").id
        self._m0 = self.model.body_mass[self._arm_id]
        self._i0 = self.model.body_inertia[self._arm_id].copy()

        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (15,), np.float32)

    # ---- helpers ------------------------------------------------------------
    def q(self):
        return self.data.qpos[self.qadr].copy()

    def qd(self):
        return self.data.qvel[self.vadr].copy()

    def ref_q(self, phase):
        """Reference joint angles [plane, abd] in radians at a phase."""
        e, p = self.ref.value(phase)
        return np.array([float(p) * D2R, float(e) * D2R])

    def _set_mass_scale(self, s):
        self.model.body_mass[self._arm_id] = self._m0 * s
        self.model.body_inertia[self._arm_id] = self._i0 * s
        mujoco.mj_setConst(self.model, self.data)

    def _obs(self):
        q, qd = self.q(), self.qd()
        ph = self.phase
        r = np.concatenate([self.ref_q(ph + o) for o in (0.0, 0.05, 0.10)])
        o = np.concatenate([q, 0.5 * qd, [np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)],
                            r, [self.tempo], self.last_a])
        return o.astype(np.float32)

    # ---- gym API ------------------------------------------------------------
    def reset(self, seed=None, options=None):
        """options (all optional, for reproducible evaluation):
        q0=(elev_deg, plane_deg), qd0=(elev_deg_s, plane_deg_s), tempo, mass_scale."""
        super().reset(seed=seed)
        opts = options or {}
        rng = self.np_random
        mujoco.mj_resetData(self.model, self.data)

        self.tempo = float(opts.get("tempo", rng.uniform(0.8, 1.25) if self.randomize else 1.0))
        self._set_mass_scale(float(opts.get("mass_scale", rng.uniform(0.8, 1.25) if self.randomize else 1.0)))

        if "q0" in opts:
            elev0, plane0 = opts["q0"]
            ve, vp = opts.get("qd0", (0.0, 0.0))
            phase0 = self.ref.phase_of(elev0, ve)
        elif self.randomize and rng.random() < 0.25:      # start on the rep
            phase0 = float(rng.uniform())
            elev0, plane0 = (float(x) for x in self.ref.value(phase0))
            de, dp = self.ref.rate(np.array([phase0]))
            ve, vp = float(de[0]) / self.ref.tau * self.tempo, float(dp[0]) / self.ref.tau * self.tempo
        else:                                              # anywhere
            elev0, plane0 = rng.uniform(0, 150), rng.uniform(-40, 40)
            ve, vp = rng.uniform(-30, 30), rng.uniform(-10, 10)
            phase0 = self.ref.phase_of(elev0, ve)

        self.data.qpos[self.qadr[0]], self.data.qpos[self.qadr[1]] = plane0 * D2R, elev0 * D2R
        self.data.qvel[self.vadr[0]], self.data.qvel[self.vadr[1]] = vp * D2R, ve * D2R
        mujoco.mj_forward(self.model, self.data)

        self.phase = float(phase0)
        self.dphase = DT * self.tempo / self.ref.tau
        self.t = 0
        self.last_a = np.zeros(2)
        self._ghost()
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = np.clip(self.q() + a * DELTA_MAX, self.ctrl_lo, self.ctrl_hi)
        for _ in range(self.n_sub):
            mujoco.mj_step(self.model, self.data)
        self.phase = (self.phase + self.dphase) % 1.0
        self.t += 1

        q = self.q()
        qr = self.ref_q(self.phase)
        e_plane, e_elev = (q - qr) / D2R
        d = np.sqrt((e_elev / 30.0) ** 2 + (e_plane / 30.0) ** 2)
        reward = 0.8 * np.exp(-d ** 2) + 0.2 * np.exp(-d)
        reward -= 0.02 * float(np.sum((a - self.last_a) ** 2))
        reward -= 2e-5 * float(np.sum(self.data.actuator_force ** 2))
        qd_deg = self.qd() / D2R
        if self.speed_penalty > 0 and self.speed_limit:
            excess = np.maximum(0.0, np.abs(qd_deg) - self.speed_limit) / self.speed_limit
            reward -= self.speed_penalty * float(np.sum(excess ** 2))
        self.last_a = a

        terminated = False
        if not np.all(np.isfinite(self.data.qpos)):
            reward, terminated = -5.0, True
        self._ghost()
        info = {"elev_deg": q[1] / D2R, "plane_deg": q[0] / D2R,
                "ref_elev_deg": qr[1] / D2R, "ref_plane_deg": qr[0] / D2R,
                "elev_err_deg": e_elev, "plane_err_deg": e_plane, "phase": self.phase,
                "elev_vel_deg_s": qd_deg[1], "plane_vel_deg_s": qd_deg[0]}
        return self._obs(), float(reward), terminated, self.t >= self.max_steps, info

    # ---- rendering ----------------------------------------------------------
    def _ghost(self):
        self.data.mocap_pos[0] = SHOULDER + ARM_LEN * direction_from_angles(*self.ref_q(self.phase))

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data, camera="front")
        return self._renderer.render()
