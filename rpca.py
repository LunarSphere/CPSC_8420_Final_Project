"""
rpca.py -- Low-rank + sparse video decomposition (A1: video background separation).

Problem (Lagrangian / "stable PCP" form, Zhou et al. 2010):

    min_{L,S}  F(L,S) = 1/2 ||M - L - S||_F^2 + tau ||L||_* + lam ||S||_1

Solved by exact block-coordinate descent (BCD):
    L <- SVT_tau(M - S)      (singular value thresholding, Cai-Candes-Shen 2010)
    S <- soft_lam(M - L)     (entrywise soft thresholding)

Also contains: baselines (temporal median, rank-r truncated SVD), the
equality-constrained PCP solved by an inexact augmented Lagrangian method
(Candes et al. 2011), a randomized-SVD variant, a masked (missing-pixel)
variant, a synthetic-video generator with ground truth, metrics and I/O.
"""
from __future__ import annotations

import glob
import os
import time
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------
# Proximal operators
# ----------------------------------------------------------------------------

def soft(X: np.ndarray, lam: float) -> np.ndarray:
    """Entrywise soft thresholding: prox of lam*||.||_1."""
    return np.sign(X) * np.maximum(np.abs(X) - lam, 0.0)


def svt(X: np.ndarray, tau: float, rank_hint: int | None = None,
        randomized: bool = False, oversample: int = 10, n_iter: int = 2,
        rng: np.random.Generator | None = None):
    """Singular value thresholding: prox of tau*||.||_*.

    Returns (L, rank, nuclear_norm_of_L). With randomized=True, only the top (rank_hint+oversample)
    singular triplets are computed by a randomized range finder (Halko et al.).
    That is exact whenever the true number of singular values above tau is
    smaller than the sketch size; the caller grows rank_hint if it is not.
    """
    if randomized and rank_hint is not None:
        k = min(rank_hint + oversample, min(X.shape))
        U, s, Vt = randomized_svd(X, k, n_iter=n_iter, rng=rng)
    else:
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s_thr = np.maximum(s - tau, 0.0)
    r = int(np.count_nonzero(s_thr))
    if r == 0:
        return np.zeros_like(X), 0, 0.0
    return (U[:, :r] * s_thr[:r]) @ Vt[:r], r, float(s_thr.sum())


def randomized_svd(X: np.ndarray, k: int, n_iter: int = 2,
                   rng: np.random.Generator | None = None):
    """Randomized truncated SVD (Halko, Martinsson, Tropp 2011)."""
    rng = np.random.default_rng(0) if rng is None else rng
    m, n = X.shape
    Omega = rng.standard_normal((n, k))
    Y = X @ Omega
    Q, _ = np.linalg.qr(Y)
    for _ in range(n_iter):           # power iterations sharpen the spectrum
        Q, _ = np.linalg.qr(X.T @ Q)
        Q, _ = np.linalg.qr(X @ Q)
    B = Q.T @ X
    Ub, s, Vt = np.linalg.svd(B, full_matrices=False)
    return Q @ Ub, s, Vt


def nuclear_norm(X: np.ndarray) -> float:
    return float(np.linalg.svd(X, compute_uv=False).sum())


def objective(M, L, S, tau, lam, mask=None, nucL=None) -> float:
    """F(L,S). Pass nucL (= ||L||_*, known for free after an SVT) to skip an SVD."""
    R = M - L - S
    if mask is not None:
        R = R * mask
    nucL = nuclear_norm(L) if nucL is None else nucL
    return 0.5 * float(np.sum(R * R)) + tau * nucL + lam * float(np.abs(S).sum())


def default_params(M: np.ndarray, sigma: float):
    """Starting point from the assignment: tau = sigma(sqrt p + sqrt T),
    lam = tau / sqrt(max(p, T))."""
    p, T = M.shape
    tau = sigma * (np.sqrt(p) + np.sqrt(T))
    lam = tau / np.sqrt(max(p, T))
    return tau, lam


def estimate_sigma(M: np.ndarray, rank: int = 3) -> float:
    """Robust noise standard deviation estimate.

    1) MAD of temporal first differences: for a static pixel x_{t+1}-x_t =
       n_{t+1}-n_t has std sqrt(2)*sigma, and moving objects are outliers that
       the median ignores. Accurate for continuous-valued noise.
    2) Fallback for 8-bit compressed video, where most static pixels repeat
       exactly so the MAD of differences collapses to ~0: MAD of the residual
       of a rank-`rank` fit (slightly over-estimates, as foreground leaks in).
    """
    D = np.diff(M, axis=1)
    s1 = 1.4826 * np.median(np.abs(D - np.median(D))) / np.sqrt(2)
    if s1 > 1.5 / 255:
        return float(s1)
    U, s, Vt = randomized_svd(M, rank + 5, n_iter=3)
    R = M - (U[:, :rank] * s[:rank]) @ Vt[:rank]
    return float(1.4826 * np.median(np.abs(R - np.median(R))))


# ----------------------------------------------------------------------------
# Main algorithm: block coordinate descent
# ----------------------------------------------------------------------------

@dataclass
class RPCAResult:
    L: np.ndarray
    S: np.ndarray
    obj: list = field(default_factory=list)     # objective after each full sweep
    times: list = field(default_factory=list)   # cumulative wall time (s)
    ranks: list = field(default_factory=list)
    obj_half: list = field(default_factory=list)  # objective after the L-step
    n_iter: int = 0
    converged: bool = False


def rpca_bcd(M: np.ndarray, tau: float, lam: float, max_iter: int = 300,
             tol: float = 1e-6, mask: np.ndarray | None = None,
             randomized: bool = False, rank_init: int = 10,
             track_objective: bool = True, verbose: bool = False,
             rng: np.random.Generator | None = None) -> RPCAResult:
    """Exact block-coordinate descent for
        1/2||P_Omega(M - L - S)||_F^2 + tau||L||_* + lam||S||_1.

    mask=None means every pixel observed. With a mask (missing pixels), the
    S-block is still exact (S is set to 0 where unobserved, since only the
    l1 term remains), but the L-block is no longer a plain prox; we use the
    standard "impute then SVT" step (a proximal-gradient step with step 1,
    as in Soft-Impute, Mazumder et al. 2010), which still never increases F.

    Stopping rule: relative change ||[L;S]_k - [L;S]_{k-1}||_F / ||M||_F < tol.
    """
    M = np.asarray(M, dtype=np.float64)
    L = np.zeros_like(M)
    S = np.zeros_like(M)
    res = RPCAResult(L, S)
    normM = np.linalg.norm(M)
    rank_hint = rank_init
    t0 = time.perf_counter()
    for k in range(max_iter):
        L_old, S_old = L, S
        # ---- L-step ----
        if mask is None:
            target = M - S
        else:
            target = mask * (M - S) + (1 - mask) * L   # fill unknowns with current L
        L, r, nuc = svt(target, tau, rank_hint=rank_hint, randomized=randomized, rng=rng)
        if randomized and r >= rank_hint:            # sketch may be too small
            rank_hint = int(1.5 * r) + 5
            L, r, nuc = svt(target, tau, rank_hint=rank_hint, randomized=True, rng=rng)
        elif randomized:
            rank_hint = max(r + 2, 2)
        if track_objective:
            res.obj_half.append(objective(M, L, S, tau, lam, mask, nucL=nuc))
        # ---- S-step ----
        S = soft(M - L, lam)
        if mask is not None:
            S = S * mask
        res.times.append(time.perf_counter() - t0)
        res.ranks.append(r)
        if track_objective:
            res.obj.append(objective(M, L, S, tau, lam, mask, nucL=nuc))
        delta = np.sqrt(np.linalg.norm(L - L_old) ** 2 + np.linalg.norm(S - S_old) ** 2) / normM
        if verbose and (k % 20 == 0):
            print(f"iter {k:4d}  rank {r:3d}  delta {delta:.2e}"
                  + (f"  F {res.obj[-1]:.4e}" if track_objective else ""))
        if k > 0 and delta < tol:
            res.converged = True
            break
    res.L, res.S, res.n_iter = L, S, k + 1
    return res


def rpca_fista(M, tau, lam, max_iter=300, tol=1e-6, track_objective=True):
    """Accelerated proximal gradient (FISTA, Beck & Teboulle 2009) on the joint
    variable (L,S). The smooth part 1/2||M-L-S||^2 has Lipschitz constant 2.
    Included as a faster-converging comparison to plain BCD."""
    M = np.asarray(M, dtype=np.float64)
    L = np.zeros_like(M); S = np.zeros_like(M)
    YL, YS = L, S; t = 1.0; step = 0.5
    res = RPCAResult(L, S); normM = np.linalg.norm(M); t0 = time.perf_counter()
    for k in range(max_iter):
        G = YL + YS - M                       # gradient wrt both blocks
        L_new, r, nuc = svt(YL - step * G, step * tau)
        S_new = soft(YS - step * G, step * lam)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        YL = L_new + (t - 1) / t_new * (L_new - L)
        YS = S_new + (t - 1) / t_new * (S_new - S)
        delta = np.sqrt(np.linalg.norm(L_new - L) ** 2 + np.linalg.norm(S_new - S) ** 2) / normM
        L, S, t = L_new, S_new, t_new
        res.times.append(time.perf_counter() - t0); res.ranks.append(r)
        if track_objective:
            res.obj.append(objective(M, L, S, tau, lam, nucL=nuc))
        if k > 0 and delta < tol:
            res.converged = True; break
    res.L, res.S, res.n_iter = L, S, k + 1
    return res


# ----------------------------------------------------------------------------
# Extension: equality-constrained PCP by inexact ALM (Candes et al. 2011)
#     min ||L||_* + lam ||S||_1   s.t.  L + S = M
# ----------------------------------------------------------------------------

def pcp_ialm(M: np.ndarray, lam: float | None = None, mu: float | None = None,
             rho: float = 1.5, max_iter: int = 500, tol: float = 1e-7,
             verbose: bool = False) -> RPCAResult:
    M = np.asarray(M, dtype=np.float64)
    p, T = M.shape
    lam = 1.0 / np.sqrt(max(p, T)) if lam is None else lam
    normM = np.linalg.norm(M)
    spec = np.linalg.norm(M, 2)
    Y = M / max(spec, np.abs(M).max() / lam)      # dual init (Lin, Chen, Ma 2010)
    mu = 1.25 / spec if mu is None else mu
    mu_max = mu * 1e7
    L = np.zeros_like(M); S = np.zeros_like(M)
    res = RPCAResult(L, S); t0 = time.perf_counter()
    for k in range(max_iter):
        L, r, _ = svt(M - S + Y / mu, 1.0 / mu)
        S = soft(M - L + Y / mu, lam / mu)
        Z = M - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, mu_max)
        err = np.linalg.norm(Z) / normM
        res.times.append(time.perf_counter() - t0); res.ranks.append(r)
        res.obj.append(err)                         # primal residual for PCP
        if verbose and k % 10 == 0:
            print(f"iter {k:3d} rank {r} residual {err:.2e}")
        if err < tol:
            res.converged = True; break
    res.L, res.S, res.n_iter = L, S, k + 1
    return res


# ----------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------

def temporal_median(M: np.ndarray):
    """Background = per-pixel temporal median, repeated across frames."""
    b = np.median(M, axis=1, keepdims=True)
    L = np.repeat(b, M.shape[1], axis=1)
    return L, M - L


def truncated_svd(M: np.ndarray, r: int):
    """Background = best rank-r approximation (PCA without centering)."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    L = (U[:, :r] * s[:r]) @ Vt[:r]
    return L, M - L


# ----------------------------------------------------------------------------
# Synthetic video with ground truth
# ----------------------------------------------------------------------------

def make_synthetic_video(h=60, w=80, T=120, n_objects=3, obj_size=(8, 12),
                         noise_sigma=0.02, noise="gaussian", sp_frac=0.0,
                         illum_amp=0.15, stationary_frames=0, seed=0):
    """Static scene + slowly varying illumination (rank-2 background) + moving
    rectangles (sparse foreground) + noise.

    Returns dict with M (p x T), L_true, S_true (= M_clean - L_true, nonzero
    only on objects), mask_true (bool p x T), shape (h, w), and noise matrix.
    stationary_frames>0 makes object 0 stop for that many frames mid-clip
    (to probe the "stopped object becomes background" failure mode).
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    # textured static background in [0.2, 0.8]
    base = 0.5 + 0.15 * np.sin(6 * xx + 2) * np.cos(5 * yy) + 0.1 * (xx - yy)
    tex = rng.uniform(-0.08, 0.08, (h // 4 + 1, w // 4 + 1))
    base += np.kron(tex, np.ones((4, 4)))[:h, :w]
    shadow = np.exp(-((xx - 0.6) ** 2 + (yy - 0.3) ** 2) / 0.05)   # second background mode
    t = np.arange(T)
    gain = 1 + illum_amp * np.sin(2 * np.pi * t / T)                 # slow global light change
    shade = 0.1 * np.sin(np.pi * t / T)                              # slow local shading
    L_true = np.outer(base.ravel(), gain) + np.outer(shadow.ravel(), shade)

    clean = L_true.copy().reshape(h, w, T)
    mask = np.zeros((h, w, T), dtype=bool)
    for o in range(n_objects):
        oh, ow = rng.integers(obj_size[0], obj_size[1] + 1, size=2)
        y0 = rng.uniform(0, h - oh); x0 = rng.uniform(-ow, w)
        vy = rng.uniform(-0.3, 0.3); vx = rng.choice([-1, 1]) * rng.uniform(0.6, 1.5)
        inten = rng.choice([0.05, 0.95]) + rng.uniform(-0.05, 0.05)
        pos_y, pos_x = y0, x0
        for k in range(T):
            stop = (o == 0 and stationary_frames > 0 and
                    T // 3 <= k < T // 3 + stationary_frames)
            if not stop:
                pos_y = np.clip(pos_y + vy, 0, h - oh); pos_x = pos_x + vx
                if pos_x > w: pos_x = -ow
                if pos_x < -ow: pos_x = w
            ys, xs = int(round(pos_y)), int(round(pos_x))
            y1, y2 = max(ys, 0), min(ys + oh, h); x1, x2 = max(xs, 0), min(xs + ow, w)
            if y2 > y1 and x2 > x1:
                clean[y1:y2, x1:x2, k] = inten
                mask[y1:y2, x1:x2, k] = True
    clean = clean.reshape(h * w, T); mask = mask.reshape(h * w, T)
    S_true = clean - L_true
    if noise == "gaussian":
        N = noise_sigma * rng.standard_normal(clean.shape)
    elif noise == "saltpepper":
        N = np.zeros_like(clean)
        hit = rng.random(clean.shape) < sp_frac
        N[hit] = rng.choice([0.0, 1.0], size=hit.sum()) - clean[hit]
        N += noise_sigma * rng.standard_normal(clean.shape)
    else:
        raise ValueError(noise)
    return dict(M=clean + N, L_true=L_true, S_true=S_true, mask_true=mask,
                shape=(h, w), noise=N, clean=clean)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def rel_err(A, B) -> float:
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def detection_scores(pred: np.ndarray, truth: np.ndarray):
    pred = pred.astype(bool); truth = truth.astype(bool)
    tp = np.sum(pred & truth); fp = np.sum(pred & ~truth); fn = np.sum(~pred & truth)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(precision=float(prec), recall=float(rec), f1=float(f1))


def foreground_mask(S: np.ndarray, thresh: float = 0.0) -> np.ndarray:
    """Detected foreground = support of S (optionally |S| > thresh)."""
    return np.abs(S) > thresh


# ----------------------------------------------------------------------------
# Video I/O
# ----------------------------------------------------------------------------

def load_video(path: str, size=(160, 120), max_frames: int = 200, step: int = 1,
               start: int = 0):
    """Load a static-camera clip as a p x T matrix in [0,1] (grayscale).

    `path` may be a video file (.mp4/.avi/.mov...) or a folder of images
    (e.g. a ChangeDetection.net sequence: <seq>/input/in000001.jpg ...).
    Frames are converted to gray and resized to `size`=(width, height),
    keeping every `step`-th frame starting at `start`.
    Returns (M, (h, w)).
    """
    import cv2
    frames = []
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.jpg")) +
                       glob.glob(os.path.join(path, "*.png")))
        files = files[start::step][:max_frames]
        for f in files:
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            frames.append(cv2.resize(img, size, interpolation=cv2.INTER_AREA))
    else:
        cap = cv2.VideoCapture(path)
        i = 0
        while len(frames) < max_frames:
            ok, img = cap.read()
            if not ok:
                break
            if i >= start and (i - start) % step == 0:
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                frames.append(cv2.resize(g, size, interpolation=cv2.INTER_AREA))
            i += 1
        cap.release()
    if not frames:
        raise FileNotFoundError(f"No frames read from {path}")
    V = np.stack(frames, axis=-1).astype(np.float64) / 255.0   # h x w x T
    h, w, T = V.shape
    return V.reshape(h * w, T), (h, w)


def to_frames(X: np.ndarray, shape):
    h, w = shape
    return X.reshape(h, w, -1)
