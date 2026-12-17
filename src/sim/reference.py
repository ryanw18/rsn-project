"""Reference lateral-raise trajectory and a start-anywhere generator.

Builds the mean good rep (elevation + plane vs phase) from data/processed/reps.npz and
produces a target trajectory that starts from ANY arm state and settles onto the rep.

Why not a textbook discrete DMP: its forcing term is scaled by (goal - start). A rep
starts and ends at the same pose, so that scale is ~0 and the learned shape vanishes.
Instead the rep is treated as a periodic reference r(phase), and a critically damped
error term pulls the arm from its actual start state onto it:

    target(t) = r(phase0 + t/tau) + e(t)
    e'' = -2 w e' - w^2 e,   e(0) = y0 - r(phase0),   e'(0) = v0 - r'(phase0)/tau

This is smooth, velocity-continuous, and exact once e has decayed. Angles in DEGREES here.
"""
import numpy as np


class Reference:
    def __init__(self, phase_elev, phase_plane, durations_s, tempo=1.0):
        pe, pp = np.asarray(phase_elev, float), np.asarray(phase_plane, float)
        n = pe.shape[1]
        self.n = n
        self.elev = pe.mean(0)
        self.plane = pp.mean(0)
        self.elev_std = pe.std(0)
        self.plane_std = pp.std(0)
        for a in (self.elev, self.plane):          # make periodic: value(1) == value(0)
            gap = a[-1] - a[0]
            a -= gap * np.linspace(0, 1, n) ** 3 * 0.5
            a[-1] = a[0]
        self.tau = float(np.median(durations_s)) / tempo   # seconds per rep
        self.peak = float(self.elev.max())

    @classmethod
    def from_npz(cls, path="data/processed/reps.npz", tempo=1.0):
        d = np.load(path, allow_pickle=True)
        good = d["label"] == "good"
        off = d["offsets"]
        dur = np.diff(off)[good] / float(d["fs"])
        return cls(d["phase_elev"][good], d["phase_plane"][good], dur, tempo)

    # --- periodic evaluation -------------------------------------------------
    def _grid(self):
        return np.linspace(0.0, 1.0, self.n)

    def value(self, phase):
        p = np.mod(phase, 1.0)
        return np.interp(p, self._grid(), self.elev), np.interp(p, self._grid(), self.plane)

    def rate(self, phase, eps=1e-3):
        """d(value)/d(phase)."""
        e1, p1 = self.value(phase + eps); e0, p0 = self.value(phase - eps)
        return (e1 - e0) / (2 * eps), (p1 - p0) / (2 * eps)

    def phase_of(self, elev, vel=0.0, vel_thresh=2.0):
        """Phase on the rep closest to a given elevation.
        Moving up -> rising branch (phase<0.5); moving down -> falling branch;
        (nearly) still -> overall closest point, ties go to the rising branch."""
        g = self._grid()
        err = np.abs(self.elev - elev)
        up, dn = g <= 0.5, g > 0.5
        if vel > vel_thresh:
            m = up
        elif vel < -vel_thresh:
            m = dn
        else:
            m = np.ones_like(g, bool)
        idx = np.where(m)[0]
        return float(g[idx[np.argmin(err[idx])]]) % 1.0

    # --- start-anywhere generator -------------------------------------------
    def generate(self, y0, v0=(0.0, 0.0), duration_s=20.0, dt=0.02, omega=3.0, tempo=1.0):
        """Target trajectory (elev, plane) in degrees from start state y0=(elev, plane).
        omega = convergence rate (1/s); ~3 settles in about 1.5 s. tempo scales the rep speed (1.0 = the
        recorded median). Returns t, elev, plane, phase."""
        tau = self.tau / tempo
        t = np.arange(0.0, duration_s, dt)
        p0 = self.phase_of(y0[0], v0[0])
        ph = p0 + t / tau
        re, rp = self.value(ph)
        de0, dp0 = self.rate(np.array([p0]))
        e0 = np.array([y0[0] - re[0], y0[1] - rp[0]])
        ed0 = np.array([v0[0] - de0[0] / tau, v0[1] - dp0[0] / tau])
        decay = np.exp(-omega * t)
        err = (e0[None, :] + (ed0 + omega * e0)[None, :] * t[:, None]) * decay[:, None]
        return t, np.clip(re + err[:, 0], 0.0, 180.0), rp + err[:, 1], np.mod(ph, 1.0)
