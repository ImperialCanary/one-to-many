"""Cross-instance part matching with adjacency and geometric constraints (Section 5.3).

Appearance alone (DINOv2 similarity) matches a part *concept* well but cannot tell repeated
instances apart: the left and right pedal look the same. SOCO reports exactly this gap. The matcher
therefore scores candidate assignments (reference part r -> live segment a) with

    unary     U(r,a) = w_app * app(r,a) + w_geo * exp(-|T(c_r) - c_a|^2 / 2(sigma_geo L)^2)
    pairwise  M(ra,sb) = w_rel * exp(-|(T(c_s)-T(c_r)) - (c_b-c_a)|^2 / 2(sigma_rel L)^2)
                       + w_adj * [r~s in the part graph] * [a~b in the image]

where T is a reference->live geometric model fitted by RANSAC on appearance candidates and L is the
live object scale. A joint assignment is found by spectral matching (leading eigenvector of
diag(U) + M, greedy one-to-one discretisation). Each part's confidence is a softmax over its
candidates *and* a "not visible" option, using context scores against the joint assignment.
That probability is what the runtime shows; temperature and the null score are calibrated on the
pair dataset (see ``calibrate``).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import Model, model_kind, ransac
from .regions import RegionSet


@dataclass
class MatchConfig:
    topk: int = 4
    app_floor: float = 0.15
    w_app: float = 1.0
    w_geo: float = 1.0
    sigma_geo: float = 0.12
    w_rel: float = 0.5
    sigma_rel: float = 0.15
    w_adj: float = 0.25
    temperature: float = 0.06  # fraction of the maximum attainable score
    null_frac: float = 0.42  # score of "not visible", as a fraction of the maximum attainable score
    use_geometry: bool = True
    use_adjacency: bool = True
    one_to_one: bool = True
    ransac_iters: int = 400
    ransac_thresh: float = 0.15
    min_inliers: int = 4
    seed: int = 0

    @staticmethod
    def appearance_only(**kw) -> "MatchConfig":
        """SOCO-style nearest neighbour on part descriptors: no geometry, no graph, no one-to-one."""
        return MatchConfig(use_geometry=False, use_adjacency=False, one_to_one=False, **kw)

    @staticmethod
    def adjacency_only(**kw) -> "MatchConfig":
        return MatchConfig(use_geometry=False, use_adjacency=True, one_to_one=True, **kw)

    def max_score(self, has_model: bool) -> float:
        s = self.w_app
        if has_model:
            s += self.w_geo + self.w_rel
        if self.use_adjacency:
            s += self.w_adj
        return s


@dataclass
class Candidate:
    live: int  # index into the live RegionSet, -1 = not visible
    score: float
    prob: float = 0.0


@dataclass
class MatchResult:
    assigned: np.ndarray  # (R_ref,) live index or -1
    confidence: np.ndarray  # (R_ref,)
    candidates: list[list[Candidate]]  # per reference region, sorted by probability (includes -1)
    model: Model | None
    n_inliers: int
    scale: float
    appearance: np.ndarray  # (R_ref, R_live) cosine similarity
    predicted: np.ndarray | None  # (R_ref, d) model-predicted live positions of reference centroids
    config: MatchConfig = field(default_factory=MatchConfig)

    def probabilities(self, r: int) -> list[tuple[int, float]]:
        return [(c.live, c.prob) for c in self.candidates[r]]


def appearance_similarity(ref: RegionSet, live: RegionSet) -> np.ndarray:
    D = live.descriptors
    S = ref.descriptors @ D.T
    if ref.view_descriptors:
        for r, V in enumerate(ref.view_descriptors):
            if V is not None and len(V):
                S[r] = np.maximum(S[r], (V @ D.T).max(0))
    return S


def _robust_scale(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 1.0
    med = np.median(pts, axis=0)
    return float(max(2.0 * np.median(np.linalg.norm(pts - med, axis=1)), 1e-6))


def match(ref: RegionSet, live: RegionSet, cfg: MatchConfig | None = None) -> MatchResult:
    cfg = cfg or MatchConfig()
    Rr, Rl = len(ref), len(live)
    S = appearance_similarity(ref, live) if Rl else np.zeros((Rr, 0))
    if Rl == 0:
        cands = [[Candidate(-1, 0.0, 1.0)] for _ in range(Rr)]
        return MatchResult(np.full(Rr, -1), np.ones(Rr), cands, None, 0, 1.0, S, None, cfg)
    Sn = np.clip((S - cfg.app_floor) / (1.0 - cfg.app_floor), 0.0, 1.0)
    rng = np.random.default_rng(cfg.seed)
    k = min(cfg.topk, Rl)
    top = np.argsort(-S, axis=1)[:, :k]

    model, n_inl, pred = None, 0, None
    L = _robust_scale(live.centroids[top[:, 0]])
    if cfg.use_geometry:
        kind = model_kind(ref.space, live.space)
        cr = np.repeat(np.arange(Rr), k)
        cl = top.ravel()
        w = Sn[cr, cl]
        ok = w > 0
        cr, cl, w = cr[ok], cl[ok], w[ok]
        if len(cr):
            model, inl = ransac(kind, ref.centroids[cr], live.centroids[cl], w, cr, cfg.ransac_thresh * L,
                                cfg.ransac_iters, rng, live_groups=cl)
            n_inl = len(np.unique(cr[inl])) if model is not None else 0
            if model is not None and n_inl < cfg.min_inliers:
                model = None
        if model is not None:
            pred = model(ref.centroids)
            L = _robust_scale(pred)

    U = cfg.w_app * Sn
    if model is not None:
        d2 = np.sum((pred[:, None, :] - live.centroids[None, :, :]) ** 2, axis=2)
        U = U + cfg.w_geo * np.exp(-d2 / (2 * (cfg.sigma_geo * L) ** 2))
    U = np.where(Sn > 0, U, 0.0)

    # candidate nodes: top-k by unary per reference region
    cand_live = np.argsort(-U, axis=1)[:, :k]
    nodes_r, nodes_a = [], []
    for r in range(Rr):
        for a in cand_live[r]:
            if U[r, a] > 0:
                nodes_r.append(r)
                nodes_a.append(int(a))
    nodes_r, nodes_a = np.array(nodes_r, int), np.array(nodes_a, int)
    n = len(nodes_r)
    pairwise = (model is not None and cfg.w_rel > 0) or cfg.use_adjacency
    REL = np.zeros((n, n))
    ADJ = np.zeros((n, n))
    if n and pairwise:
        valid = (nodes_r[:, None] != nodes_r[None, :]) & (nodes_a[:, None] != nodes_a[None, :])
        if model is not None and cfg.w_rel > 0:
            dpred = pred[nodes_r][None, :, :] - pred[nodes_r][:, None, :]
            dlive = live.centroids[nodes_a][None, :, :] - live.centroids[nodes_a][:, None, :]
            REL = np.exp(-np.sum((dpred - dlive) ** 2, axis=2) / (2 * (cfg.sigma_rel * L) ** 2)) * valid
        if cfg.use_adjacency:
            ADJ = (ref.adjacency[np.ix_(nodes_r, nodes_r)] & live.adjacency[np.ix_(nodes_a, nodes_a)] & valid).astype(float)
    Mx = cfg.w_rel * REL + cfg.w_adj * ADJ
    u_nodes = U[nodes_r, nodes_a] if n else np.zeros(0)

    # spectral relaxation + greedy discretisation
    if n and pairwise:
        A = Mx + np.diag(u_nodes)
        x = np.ones(n) / np.sqrt(n)
        for _ in range(60):
            x2 = A @ x
            nrm = np.linalg.norm(x2)
            if nrm == 0:
                break
            x = x2 / nrm
        order = np.argsort(-x)
    else:
        order = np.argsort(-u_nodes)
    chosen = []
    used_r, used_a = set(), set()
    for i in order:
        r, a = nodes_r[i], nodes_a[i]
        if r in used_r or (cfg.one_to_one and a in used_a):
            continue
        chosen.append(i)
        used_r.add(r)
        used_a.add(a)
    chosen = np.array(chosen, int)

    # context scores of every candidate against the joint assignment
    has_model = model is not None
    smax = cfg.max_score(has_model)
    ref_adj = ref.adjacency
    scores = u_nodes.copy()
    if n and pairwise and len(chosen):
        others = chosen
        for i in range(n):
            o = others[nodes_r[others] != nodes_r[i]]
            if len(o) == 0:
                continue
            if has_model and cfg.w_rel > 0:
                scores[i] += cfg.w_rel * REL[i, o].mean()
            if cfg.use_adjacency:
                ra = ref_adj[nodes_r[i], nodes_r[o]]
                if ra.any():
                    scores[i] += cfg.w_adj * ADJ[i, o][ra].mean()

    candidates = _probabilities(Rr, nodes_r, nodes_a, scores, cfg, smax)
    assigned, conf = _resolve(candidates, cfg.one_to_one)
    return MatchResult(assigned, conf, candidates, model, n_inl, L, S, pred, cfg)


def _probabilities(Rr, nodes_r, nodes_a, scores, cfg: MatchConfig, smax: float) -> list[list[Candidate]]:
    T = max(cfg.temperature * smax, 1e-6)
    null = cfg.null_frac * smax
    out = []
    for r in range(Rr):
        sel = np.nonzero(nodes_r == r)[0]
        opts = [Candidate(int(nodes_a[i]), float(scores[i])) for i in sel] + [Candidate(-1, float(null))]
        z = np.array([c.score for c in opts]) / T
        z = np.exp(z - z.max())
        p = z / z.sum()
        for c, pi in zip(opts, p):
            c.prob = float(pi)
        opts.sort(key=lambda c: -c.prob)
        out.append(opts)
    return out


def _resolve(candidates: list[list[Candidate]], one_to_one: bool) -> tuple[np.ndarray, np.ndarray]:
    Rr = len(candidates)
    assigned = np.full(Rr, -1)
    conf = np.zeros(Rr)
    if not one_to_one:
        for r, opts in enumerate(candidates):
            assigned[r], conf[r] = opts[0].live, opts[0].prob
        return assigned, conf
    flat = sorted(((c.prob, r, c.live) for r, opts in enumerate(candidates) for c in opts), reverse=True)
    done, used = set(), set()
    for p, r, a in flat:
        if r in done or (a >= 0 and a in used):
            continue
        assigned[r], conf[r] = a, p
        done.add(r)
        if a >= 0:
            used.add(a)
    return assigned, conf


def rescore(res: MatchResult, temperature: float, null_frac: float) -> MatchResult:
    """Recompute probabilities with a different temperature / null score (for calibration)."""
    cfg = replace(res.config, temperature=temperature, null_frac=null_frac)
    smax = cfg.max_score(res.model is not None)
    T = max(temperature * smax, 1e-6)
    cands = []
    for opts in res.candidates:
        new = [Candidate(c.live, null_frac * smax if c.live < 0 else c.score) for c in opts]
        z = np.array([c.score for c in new]) / T
        z = np.exp(z - z.max())
        p = z / z.sum()
        for c, pi in zip(new, p):
            c.prob = float(pi)
        new.sort(key=lambda c: -c.prob)
        cands.append(new)
    assigned, conf = _resolve(cands, cfg.one_to_one)
    return MatchResult(assigned, conf, cands, res.model, res.n_inliers, res.scale, res.appearance, res.predicted, cfg)


def calibrate(results: list[tuple[MatchResult, dict[int, int]]], temps=None, nulls=None) -> tuple[float, float, float]:
    """Fit the confidence model in two decoupled parts.

    results: (match result, {ref index: correct live index or -1 if the part is not visible}).

    1. **Temperature** -- maximum likelihood of the correct candidate among the candidates, on parts that
       are visible (a correct segment outside the candidate list gets probability 1e-4). This calibrates
       how confident the system is *between* candidates.
    2. **Null score** -- the "not visible" option acts as a visibility detector: the threshold on the
       best candidate's normalised score that maximises balanced accuracy (visible vs not visible).

    A single softmax with a null option cannot represent "visible but uncertain": in any frame most parts
    are not visible, and fitting both parameters jointly drives the null score up until visible parts are
    reported missing too. Returns (temperature, null_frac, candidate NLL at the chosen temperature).
    """
    temps = temps or [0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.13, 0.17, 0.22, 0.3]
    nulls = nulls or [round(x, 2) for x in np.arange(0.1, 0.96, 0.025)]
    scores, smax, idx = [], [], []
    for res, truth in results:
        sm = res.config.max_score(res.model is not None)
        for r, correct in truth.items():
            cands = [c for c in res.candidates[r] if c.live >= 0]
            scores.append([c.score for c in cands])
            smax.append(sm)
            idx.append(-1 if correct < 0 else next((k for k, c in enumerate(cands) if c.live == correct), -2))
    if not scores:
        return (None, None, float("inf"))
    n = len(scores)
    K = max(1, max(len(sc) for sc in scores))
    S = np.full((n, K), -np.inf)
    for i, sc in enumerate(scores):
        S[i, : len(sc)] = sc
    SM = np.asarray(smax, float)
    IDX = np.asarray(idx)
    vis = IDX != -1
    # 1. temperature on visible parts, softmax over the candidates only
    best_t, best_nll = temps[0], np.inf
    sel = np.nonzero(vis)[0]
    if len(sel):
        Sv, SMv, Iv = S[sel], SM[sel], IDX[sel]
        rows = np.arange(len(sel))
        for t in temps:
            logits = Sv / np.maximum(t * SMv, 1e-6)[:, None]
            m = np.max(np.where(np.isfinite(logits), logits, -1e30), axis=1, keepdims=True)
            lse = (m + np.log(np.exp(np.where(np.isfinite(logits), logits - m, -np.inf)).sum(axis=1, keepdims=True)))[:, 0]
            logp = logits[rows, np.maximum(Iv, 0)] - lse
            logp = np.where(Iv == -2, np.log(1e-4), np.maximum(logp, np.log(1e-4)))
            nll = float(-logp.mean())
            if nll < best_nll:
                best_t, best_nll = t, nll
    # 2. null score = visibility threshold maximising balanced accuracy
    top = np.where(np.isfinite(S).any(axis=1), np.max(np.where(np.isfinite(S), S, -np.inf), axis=1), -np.inf) / SM
    best_nf, best_bacc = nulls[0], -1.0
    for nf in nulls:
        pred_vis = top > nf
        tpr = pred_vis[vis].mean() if vis.any() else 1.0
        tnr = (~pred_vis[~vis]).mean() if (~vis).any() else 1.0
        bacc = 0.5 * (tpr + tnr)
        if bacc > best_bacc + 1e-12:
            best_nf, best_bacc = nf, bacc
    return best_t, float(best_nf), best_nll
