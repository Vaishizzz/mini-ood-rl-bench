"""Mini replication of OOD-RL-Bench (Mittag, Dazeley & Vamplew, arXiv:2607.12523v1).

Implementation details follow the authors' Apache-2.0 repository
(github.com/ood-rl-bench/ood-rl-bench), rewritten compactly in NumPy.

    pip install numpy "gymnasium[box2d]"
    python mini_ood_rl_bench.py                                   # heuristic policy
    python mini_ood_rl_bench.py --checkpoint dqn_flat_best.pt     # authors' DQN
    python mini_ood_rl_bench.py --checkpoint dqn_flat_best.pt --full   # 30 ID / 20 OOD
"""
import argparse
import math
import zipfile

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d import lunar_lander as ll

T, ONSET = 500, 500 // 3


# ---------------- Policy and rollouts ----------------
def load_policy(path):
    """Return f(state, env) -> action."""
    if path is None:
        return lambda s, env: int(ll.heuristic(env.unwrapped, s))
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]
    w = [np.frombuffer(z.read(f"{root}/data/{i}"), dtype="<f4") for i in range(6)]
    W1, W2, W3 = w[0].reshape(128, 8), w[2].reshape(128, 128), w[4].reshape(4, 128)

    def act(s, env):
        h = np.maximum(W1 @ s + w[1], 0)
        h = np.maximum(W2 @ h + w[3], 0)
        return int(np.argmax(W3 @ h + w[5]))
    return act


def write_state(env, o):
    """Push a modified observation back into the Box2D lander."""
    u = env.unwrapped
    xh, yh = ll.VIEWPORT_W / ll.SCALE / 2, ll.VIEWPORT_H / ll.SCALE / 2
    u.lander.position = (float(o[0] * xh + xh),
                         float(o[1] * yh + u.helipad_y + ll.LEG_DOWN / ll.SCALE))
    u.lander.linearVelocity = (float(o[2] * ll.FPS / xh), float(o[3] * ll.FPS / yh))
    u.lander.angle = float(o[4])
    u.lander.angularVelocity = float(o[5] * ll.FPS / 20.0)
    u.lander.awake = True


def rollout(policy, seed, fault=None, sev=0.0):
    """Collect T steps (auto-reset on episode end). `fault` = online anomaly."""
    env = gym.make("LunarLander-v3")
    rng = np.random.RandomState(seed)
    s, _ = env.reset(seed=seed)
    S, A, S2, D, resets, held = [], [], [], [], 0, None
    for t in range(T):
        a = rng.randint(4) if rng.rand() < 0.05 else policy(s, env)
        executed = a
        if fault == "stuck_actuator" and t >= ONSET:
            held = a if held is None else held
            if rng.rand() < sev:
                executed = held
            else:
                held = a
        s2, _, term, trunc, _ = env.step(executed)
        scale = 1.0
        if t >= ONSET:
            if fault == "dynamics_scaling":
                scale = 1 + 1.5 * sev
            elif fault == "gradual_drift":
                scale = 1 + 1.5 * sev * min(1.0, (t - ONSET) / 200)
            elif fault == "action_conditioned_dynamics" and a == 2:
                scale = 1 - 0.8 * sev  # repo formula; the paper text says 1 + 1.5*sev
        if scale != 1.0:
            legs = s2[6:8].copy()
            s2 = (s + (s2 - s) * scale).astype(np.float32)
            s2[6:8] = legs
            write_state(env, s2)
            term = term or env.unwrapped.game_over or abs(s2[0]) >= 1.0
        done = bool(term or trunc)
        S.append(s); A.append(a); S2.append(s2); D.append(done)
        s = s2
        if done:
            resets += 1
            s, _ = env.reset(seed=seed + resets * 7919)
            held = None
    env.close()
    return dict(s=np.array(S, float), a=np.array(A), s2=np.array(S2, float), d=np.array(D))


# ---------------- Post-hoc injectors ----------------
def inject(tr, name, sev, rng):
    # obs = observations at timepoints 0..T, so s and s2 stay consistent
    obs = np.vstack([tr["s"], tr["s2"][-1:]])
    out, start = obs.copy(), ONSET
    n = T + 1 - ONSET
    if name == "gaussian_state_noise":
        out[ONSET:] += rng.normal(size=(n, 8)) * sev * tr["s"].std(0)
    elif name == "state_feature_dropout":
        out[ONSET:] *= rng.random((n, 8)) >= 0.8 * sev
    elif name == "correlation_break":
        for d in rng.choice(8, max(1, int(sev * 8)), replace=False):
            out[ONSET:, d] = rng.permutation(out[ONSET:, d])
    elif name == "regime_switch":
        mu, sd = obs[:ONSET].mean(0), obs[:ONSET].std(0)
        out[ONSET:] = mu + (obs[ONSET:] - mu) * (1 + 2 * sev) + 2 * sev * sd
    elif name == "observation_delay":
        k = max(1, math.ceil(sev * 10))
        out[ONSET:] = obs[ONSET - k:T + 1 - k]
        start = ONSET + k  # repo labels from onset + delay
    s2 = tr["s2"] + (out[1:] - obs[1:])
    return {**tr, "s": out[:T], "s2": s2}, start


# ---------------- Tiny NumPy MLP with Adam ----------------
class MLP:
    def __init__(self, sizes, rng):
        self.p = []
        for i, o in zip(sizes[:-1], sizes[1:]):
            self.p += [rng.normal(0, np.sqrt(2 / i), (i, o)), np.zeros(o)]

    def forward(self, x):
        self.h = [x]
        for k in range(0, len(self.p), 2):
            x = x @ self.p[k] + self.p[k + 1]
            if k < len(self.p) - 2:
                x = np.maximum(x, 0)
            self.h.append(x)
        return x

    def fit(self, X, Y, rng, epochs, gaussian=False, lr=1e-3):
        m = [np.zeros_like(p) for p in self.p]
        v = [np.zeros_like(p) for p in self.p]
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), 256):
                b = order[start:start + 256]
                out = self.forward(X[b])
                if gaussian:  # NLL; outputs are [mean, log-variance]
                    mu, raw = np.split(out, 2, axis=1)
                    lv = np.clip(raw, -10, 0.5)
                    iv, err = np.exp(-lv), mu - Y[b]
                    g = np.hstack([err * iv, 0.5 * (1 - err ** 2 * iv) * (raw == lv)]) / len(b)
                else:
                    g = 2 * (out - Y[b]) / out.size
                grads = [None] * len(self.p)
                for k in range(len(self.p) - 2, -1, -2):
                    i = k // 2
                    grads[k], grads[k + 1] = self.h[i].T @ g, g.sum(0)
                    g = (g @ self.p[k].T) * (self.h[i] > 0)
                step += 1
                for j, gr in enumerate(grads):
                    m[j] = 0.9 * m[j] + 0.1 * gr
                    v[j] = 0.999 * v[j] + 0.001 * gr ** 2
                    self.p[j] -= lr * (m[j] / (1 - 0.9 ** step)) / (
                        np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)
        return self


# ---------------- Detectors: fit(list) / score(traj) ----------------
def cat(trs, key):
    return np.concatenate([t[key] for t in trs])


def episodes(d):
    cuts = [0] + [i + 1 for i in np.flatnonzero(d[:-1])] + [len(d)]
    return zip(cuts[:-1], cuts[1:])


class Detector:
    pct = 95

    def __init__(self, seed=42):
        self.rng = np.random.RandomState(seed)

    def calibrate(self, trs):
        scores = np.concatenate([self.score(t) for t in trs])
        self.threshold = np.percentile(scores, self.pct)


class Mahalanobis(Detector):
    def fit(self, trs):
        X = cat(trs, "s")
        self.mu = X.mean(0)
        self.P = np.linalg.inv(np.cov(X.T) + 1e-5 * np.eye(8))

    def score(self, t):
        d = t["s"] - self.mu
        return np.sqrt(np.maximum((d @ self.P * d).sum(1), 0))


class KDE(Detector):
    def fit(self, trs):
        X = cat(trs, "s")
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        idx = self.rng.choice(len(X), min(3000, len(X)), replace=False)
        self.X = (X[idx] - self.mu) / self.sd
        self.h = len(self.X) ** (-1 / 12)  # Scott's rule, d=8

    def score(self, t):
        Z = (t["s"] - self.mu) / self.sd
        d2 = (Z ** 2).sum(1)[:, None] + (self.X ** 2).sum(1) - 2 * Z @ self.X.T
        e = -d2 / (2 * self.h ** 2)
        mx = e.max(1)
        return -(mx + np.log(np.exp(e - mx[:, None]).mean(1)))


class CUSUM(Detector):
    pct = 80

    def fit(self, trs):
        X = cat(trs, "s")
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8

    def score(self, t):
        z = (t["s"] - self.mu) / self.sd
        out = np.zeros(T)
        for a, b in episodes(t["d"]):
            up = down = np.zeros(8)
            for i in range(a, b):
                up = np.maximum(0, 0.95 * up + z[i] - 0.5)
                down = np.maximum(0, 0.95 * down - z[i] - 0.5)
                out[i] = np.maximum(up, down).mean()
        return out


class TimeSeriesFeatures(Detector):
    def features(self, t):
        rows = []
        for a, b in episodes(t["d"]):
            for i in range(a, b):
                w = t["s"][max(a, i - 20):i + 1]
                df = np.diff(w, axis=0) if len(w) > 1 else np.zeros((1, 8))
                rows.append(np.r_[w.mean(0), w.std(0), df.mean(0), df.std(0), np.ptp(w, axis=0)])
        return np.array(rows)

    def fit(self, trs):
        F = np.concatenate([self.features(t) for t in trs])
        self.mu, self.sd = F.mean(0), np.maximum(F.std(0), 1e-8)

    def score(self, t):
        return np.abs((self.features(t) - self.mu) / self.sd).mean(1)


class Autoencoder(Detector):
    def fit(self, trs):
        X = cat(trs, "s")
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        self.net = MLP([8, 64, 2, 64, 8], self.rng).fit(Z, Z, self.rng, 50)

    def score(self, t):
        Z = (t["s"] - self.mu) / self.sd
        return np.linalg.norm(self.net.forward(Z) - Z, axis=1)


class Dynamics(Detector):
    """Shared preprocessing: (state, one-hot action) -> standardised state delta."""
    def data(self, trs):
        X = np.hstack([cat(trs, "s"), np.eye(4)[cat(trs, "a")]])
        return X, cat(trs, "s2") - cat(trs, "s")

    def fit(self, trs, gaussian=False, hidden=64, epochs=50):
        X, Y = self.data(trs)
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-6
        X, Y = (X - self.xm) / self.xs, (Y - self.ym) / self.ys
        self.nets = []
        for _ in range(5):  # bootstrapped ensemble
            idx = self.rng.randint(0, len(X), len(X))
            net = MLP([12, hidden, hidden, 16 if gaussian else 8], self.rng)
            self.nets.append(net.fit(X[idx], Y[idx], self.rng, epochs, gaussian))


class Disagreement(Dynamics):
    def score(self, t):
        X = (self.data([t])[0] - self.xm) / self.xs
        return np.std([n.forward(X) for n in self.nets], axis=0).mean(1)


class PEDM(Dynamics):
    def fit(self, trs):
        super().fit(trs, gaussian=True, hidden=128, epochs=80)

    def calibrate(self, trs):
        self.threshold = max(self.score(t).max() for t in trs)

    def score(self, t):
        X, delta = self.data([t])
        X, rng = (X - self.xm) / self.xs, np.random.RandomState(0)
        best = np.full(T, np.inf)
        for net in self.nets:  # minimum error over members and particles
            mu, lv = np.split(net.forward(X), 2, axis=1)
            mu = mu * self.ys + self.ym
            sd = np.exp(0.5 * np.clip(lv, -10, 0.5)) * self.ys
            particles = mu[:, None] + sd[:, None] * rng.normal(size=(T, 100, 8))
            best = np.minimum(best, ((particles - delta[:, None]) ** 2).mean(2).min(1))
        return best


class Lyapunov(Detector):
    def raw(self, t):
        P, Q = (t["s"] - self.mu) @ self.V, (t["s2"] - self.mu) @ self.V
        w, lam = 25, np.full(T, np.nan)
        for i in range(w, T):
            if t["d"][i - w:i].any():
                lam[i] = lam[i - 1]
                continue
            a, b = P[i - w:i] - P[i - w:i].mean(0), Q[i - w:i] - Q[i - w:i].mean(0)
            J = np.linalg.solve(a.T @ a + 1e-4 * np.eye(a.shape[1]), a.T @ b)
            lam[i] = np.log(max(np.linalg.svd(J, compute_uv=False)[0], 1e-10))
        return lam

    def fit(self, trs):
        X = cat(trs, "s")
        self.mu = X.mean(0)
        val, vec = np.linalg.eigh(np.cov(X.T))
        val, vec = val[::-1], vec[:, ::-1]
        k = np.searchsorted(np.cumsum(val) / val.sum(), 0.95) + 1
        self.V = vec[:, :k]
        lam = np.concatenate([self.raw(t) for t in trs])
        self.m, self.sd = np.nanmean(lam), np.nanstd(lam) + 1e-8

    def score(self, t):
        z = np.abs(np.nan_to_num(self.raw(t), nan=self.m) - self.m) / self.sd
        out = np.zeros(T)
        for a, b in episodes(t["d"]):
            for i in range(a, b):
                out[i] = z[max(a, i - 19):i + 1].mean()
        return out


# ---------------- Matched-time metrics ----------------
def metrics(ood, clean, start, threshold):
    pos, neg = ood[start:], clean[start:]
    ranked = np.sort(neg)
    auroc = (np.searchsorted(ranked, pos, "left")
             + np.searchsorted(ranked, pos, "right")).mean() / (2 * len(neg))
    scores = np.r_[pos, neg]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(y[order])
    last = np.r_[np.diff(scores[order]) != 0, True]  # handle tied scores
    precision = tp[last] / (np.flatnonzero(last) + 1)
    auprc = np.sum(np.diff(np.r_[0, tp[last] / len(pos)]) * precision)
    t95 = np.sort(pos)[::-1][math.ceil(0.95 * len(pos)) - 1]
    fpr95 = (neg >= t95).mean()
    hits = np.flatnonzero(pos >= threshold)
    delay = hits[0] if len(hits) else T - start
    return auroc, auprc, fpr95, delay


# ---------------- Experiment ----------------
POSTHOC = {"gaussian_state_noise": 1.0, "state_feature_dropout": 0.9,
           "correlation_break": 1.0, "regime_switch": 0.8, "observation_delay": 1.0}
ONLINE = {"stuck_actuator": 1.0, "dynamics_scaling": 0.8,
          "action_conditioned_dynamics": 0.9, "gradual_drift": 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    n_id, n_ood = (30, 20) if args.full else (15, 5)
    policy = load_policy(args.checkpoint)

    print(f"Collecting {n_id} in-distribution trajectories...", flush=True)
    ident = [rollout(policy, seed) for seed in range(n_id)]
    n_cal = max(1, round(0.1 * n_id))
    train, cal = ident[:-n_cal], ident[-n_cal:]

    classes = [PEDM, TimeSeriesFeatures, KDE, Disagreement, Autoencoder,
               Mahalanobis, Lyapunov, CUSUM]
    detectors = {}
    for cls in classes:
        print(f"Fitting {cls.__name__}...", flush=True)
        d = cls()
        d.fit(train)
        d.calibrate(cal)
        detectors[cls.__name__] = d

    clean = [rollout(policy, 2000 + i) for i in range(n_ood)]
    clean_scores = {n: [d.score(t) for t in clean] for n, d in detectors.items()}

    table = {n: [] for n in detectors}
    for name, sev in {**POSTHOC, **ONLINE}.items():
        if name in POSTHOC:
            rng = np.random.RandomState(7)
            perturbed = [inject(t, name, sev, rng) for t in clean]
        else:
            perturbed = [(rollout(policy, 2000 + i, name, sev), ONSET) for i in range(n_ood)]
        print(f"\n{name} (severity {sev})")
        print(f"  {'detector':<20}{'AUROC':>7}{'AUPRC':>7}{'FPR95':>7}{'delay':>7}")
        for n, d in detectors.items():
            res = np.mean([metrics(d.score(p), c, start, d.threshold)
                           for (p, start), c in zip(perturbed, clean_scores[n])], axis=0)
            table[n].append(res)
            print(f"  {n:<20}{res[0]:7.3f}{res[1]:7.3f}{res[2]:7.3f}{res[3]:7.1f}", flush=True)

    print(f"\nMean over 9 anomalies\n  {'detector':<20}{'AUROC':>7}{'AUPRC':>7}{'FPR95':>7}{'delay':>7}")
    for n, res in sorted(table.items(), key=lambda kv: -np.mean(kv[1], axis=0)[0]):
        r = np.mean(res, axis=0)
        print(f"  {n:<20}{r[0]:7.3f}{r[1]:7.3f}{r[2]:7.3f}{r[3]:7.1f}")


if __name__ == "__main__":
    main()
