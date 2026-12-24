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
Temperature and the null score are calibrated on the pair dataset (see ``calibrate``).

Between two 3D frames T is a turn about the vertical plus a shift at scale 1 (``geometry_3d``), because
every instance frame is upright and in metres. When both frames are canonical object frames
(``canonical_frames``) the identity competes with the RANSAC samples and is the model of last resort.

A fitted model is accepted on its support, in two tests. It needs ``min_inliers`` one-to-one inliers:
distinct reference parts on distinct live regions. Between two 3D frames it must also score
``chance_margin`` times what the same fit reaches when the live positions are shuffled
(``geometry.chance_fit``): a scan lifted into 200 pieces against a frame of 22 segments gives a model
fitted to nothing 5 to 12 one-to-one inliers, so no fixed count separates an alignment from chance there.
With canonical frames a sampled model must in addition beat the canonical one by ``canonical_margin``.

Two numbers are kept apart for a part without a segment: ``p_not_visible`` is the matcher's probability of
"not visible"; the confidence of the geometry-fallback placement made for it is ``fallback_hit_rate``, the
measured rate at which such placements are right (see ``placement.place_anchors``). The first real run
showed the former as the latter, and it carried no signal (docs/real-capture-improvements.md, cause 5).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import Model, chance_fit, identity_model, model_kind, one_to_one_inliers, ransac_fit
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
    min_inliers: int = 4  # one-to-one inliers: distinct reference parts on distinct live regions
    seed: int = 0
    # 3D -> 3D model: "upright" (yaw + shift, scale 1) | "similarity" (legacy: free rotation and scale)
    geometry_3d: str = "upright"
    up_axis: tuple = (0.0, 1.0, 0.0)
    # True when the reference frame and the live 3D frame are both canonical object frames (upright, metres,
    # same origin and front convention). Then the identity competes as a hypothesis and is the model of last resort.
    canonical_frames: bool = False
    # with canonical_frames, a fitted model turning further than this from the canonical one is not accepted
    # (its yaw; for geometry_3d="similarity" also its tilt, unless max_tilt_deg says otherwise)
    canonical_max_yaw_deg: float = 45.0
    # measured rate at which a geometry-fallback placement is correct (synthetic calibration split; re-fit on real pairs)
    fallback_hit_rate: float = 0.07
    # "hit_rate" | "not_visible" (legacy: report P(not visible); kept only to reproduce earlier results)
    fallback_confidence: str = "hit_rate"
    # plausibility limits for geometry_3d="similarity" (tilt off the up axis, (min, max) scale); None = the legacy free fit
    # (with canonical_frames the tilt is measured relative to the canonical model)
    max_tilt_deg: float | None = None
    scale_bounds: tuple | None = None
    # a fitted 3D -> 3D model must score more than this many times what the same fit reaches on shuffled live positions
    # (``geometry.chance_fit``): clearly more than chance support. 0 = no such test, as in the first version.
    # 1.5 comes from toy scenes (python/tests/test_transfer_core.py); re-fit on real pairs.
    chance_margin: float = 1.5
    # with canonical_frames, a sampled model replaces the canonical one only if it scores more than this many times
    # as much: the canonical frame is prior knowledge, a sample is the best of hundreds of tries. 1 = any higher score.
    canonical_margin: float = 1.5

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
    confidence: np.ndarray  # (R_ref,) probability of the assigned option; for an unassigned part: P(not visible)
    candidates: list[list[Candidate]]  # per reference region, sorted by probability (includes -1)
    model: Model | None
    n_inliers: int  # one-to-one inliers of ``model``, or of the best fit when it had too few to be accepted
    scale: float
    appearance: np.ndarray  # (R_ref, R_live) cosine similarity
    predicted: np.ndarray | None  # (R_ref, d) model-predicted live positions of reference centroids
    config: MatchConfig = field(default_factory=MatchConfig)
    p_not_visible: np.ndarray | None = None  # (R_ref,) probability of each part's "not visible" option
    model_source: str = "none"  # "ransac" (a sample) | "canonical" (the canonical model, or refined from it) | "none"
    support: float = 0.0  # robust score of the best fit, accepted or not (weight x closeness over its one-to-one inliers)
    chance_support: float | None = None  # the same on shuffled live positions; None when the chance test did not run

    def __post_init__(self) -> None:
        if self.p_not_visible is None:
            self.p_not_visible = np.array([next((c.prob for c in opts if c.live < 0), 0.0) for opts in self.candidates],
                                          float)

    def probabilities(self, r: int) -> list[tuple[int, float]]:
        return [(c.live, c.prob) for c in self.candidates[r]]


class FeatureMismatch(ValueError):
    """The part descriptors of a reference and the feature extractor in use do not go together."""


def check_features(n_ref: int, extractor, machine: str, lifted_with: dict | None = None,
                   can_choose: bool = True) -> None:
    """Raise FeatureMismatch, in one line that says what to do, when the part descriptors of a reference
    (``n_ref`` numbers each) are not what ``extractor`` gives (its ``dim``; an extractor object or its info).

    A reference lifted with one extractor and matched with another otherwise fails in the first matrix
    product, deep inside the matching and after the frame was segmented. Callers that know the extractor
    before they look at a frame (``cwar eval``, ``cwar eval-pairs``, the transfer service) ask here first.
    ``machine`` names the reference in the message, ``lifted_with`` is the part map's own record of its
    extractor (``PartMap.feature``), and ``can_choose`` says whether the caller has a --features option.
    Only the number of values is compared: two extractors of one size are not told apart here.
    """
    if isinstance(extractor, dict):
        info = extractor
    else:
        info = extractor.info() if callable(getattr(extractor, "info", None)) else {}
        info = {"name": getattr(extractor, "name", None), "dim": getattr(extractor, "dim", None), **info}
    dim = info.get("dim")
    if not dim or not n_ref or int(dim) == int(n_ref):
        return
    # what --features takes: the model's short name where there is one (dinov2-small, dinov2-base), else the name
    option = lambda i: str(i.get("model") or i.get("name") or "").split("/")[-1]  # noqa: E731
    was, now = option(lifted_with or {}), option(info)
    again = f"lift it again with the features in use (cwar lift --features {now})" if now \
        else "lift it again with the features in use"
    now = now or "the extractor in use"
    other = (f", or run with the features it was lifted with (--features {was})" if was
             else ", or run with the features it was lifted with") if can_choose else ""
    raise FeatureMismatch(f"{machine} was lifted with other features than the ones in use: its part descriptors have "
                          f"{int(n_ref)} numbers{f' ({was})' if was else ''}, {now} gives {int(dim)}; {again}{other}")


def appearance_similarity(ref: RegionSet, live: RegionSet) -> np.ndarray:
    D = live.descriptors
    if len(D) and len(ref.descriptors) and ref.descriptors.shape[1] != D.shape[1]:
        # callers check before a frame is read (``check_features``); this is the net under the ones that do not
        raise FeatureMismatch(f"the reference was lifted with other features than the ones in use: its part "
                              f"descriptors have {ref.descriptors.shape[1]} numbers, the live regions have "
                              f"{D.shape[1]}; lift the reference again with the features in use, or run with the "
                              f"features it was lifted with")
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


THRESH_SCALE_FLOOR = 0.25  # 3D -> 3D: least inlier-threshold scale, as a share of the reference layout's spread


def as_3d_frame(live: RegionSet) -> RegionSet:
    """A live set without any region, marked as the 3D frame it was asked for; any other set unchanged.

    ``live_regions(..., use_3d=True)`` returns a frame in which nothing was segmented as an empty 2D set,
    and ``match`` cannot tell that from a frame without depth: it then has no canonical model of last resort
    and nothing is placed. A caller that asked for 3D regions passes the result through here.
    """
    if len(live) or live.space == "3d":
        return live
    return replace(live, space="3d", centroids=np.zeros((0, 3)), points=[])


def _canonical_model(ref: RegionSet, live: RegionSet, cfg: MatchConfig, canonical: Model | None) -> Model | None:
    """The canonical-frame hypothesis, when it applies: geometry on, both spaces 3D, canonical_frames set."""
    if not (cfg.canonical_frames and cfg.use_geometry and ref.space == "3d" and live.space == "3d"):
        return None
    return canonical if canonical is not None else identity_model()


def match(ref: RegionSet, live: RegionSet, cfg: MatchConfig | None = None, canonical: Model | None = None) -> MatchResult:
    """Match reference parts to live regions.

    canonical: with ``cfg.canonical_frames``, the reference -> live model the canonical frames imply. The
    default is the identity: live coordinates are the target's object frame. A caller whose live 3D frame is
    an upright world frame passes the object -> world pose instead; ``canonical_max_yaw_deg`` is then measured
    relative to it. Ignored without ``canonical_frames``, and for 2D live regions.

    A live set without regions gets the canonical model only if it is marked as a 3D frame, which
    ``live_regions`` does not do for an empty frame: pass its result through ``as_3d_frame``.

    The result carries ``support`` (robust score of the best fit) and, when the chance test ran,
    ``chance_support``: their ratio against ``chance_margin`` says how clear the decision was.
    """
    cfg = cfg or MatchConfig()
    Rr, Rl = len(ref), len(live)
    S = appearance_similarity(ref, live) if Rl else np.zeros((Rr, 0))
    canon = _canonical_model(ref, live, cfg, canonical)
    if Rl == 0:
        # nothing was segmented: every part is "not visible". With canonical frames the reference position is
        # still a meaningful place to point at, so the model of last resort is returned for the fallback.
        cands = [[Candidate(-1, 0.0, 1.0)] for _ in range(Rr)]
        if canon is None:
            return MatchResult(np.full(Rr, -1), np.ones(Rr), cands, None, 0, 1.0, S, None, cfg)
        pred = canon(ref.centroids)
        return MatchResult(np.full(Rr, -1), np.ones(Rr), cands, canon, 0, _robust_scale(pred), S, pred, cfg,
                           model_source="canonical")
    Sn = np.clip((S - cfg.app_floor) / (1.0 - cfg.app_floor), 0.0, 1.0)
    rng = np.random.default_rng(cfg.seed)
    k = min(cfg.topk, Rl)
    top = np.argsort(-S, axis=1)[:, :k]

    model, n_inl, pred, source = None, 0, None, "none"
    support, chance = 0.0, None
    both_3d = ref.space == "3d" and live.space == "3d"
    L = _robust_scale(live.centroids[top[:, 0]])
    if both_3d:
        # L is the spread of the live regions the reference parts look like, each counted once per part. When
        # most parts look like the same region it collapses, and the inlier threshold with it; between two
        # frames in metres the reference layout bounds it from below.
        L = max(L, THRESH_SCALE_FLOOR * _robust_scale(ref.centroids))
    if cfg.use_geometry:
        kind = model_kind(ref.space, live.space, cfg.geometry_3d)
        cr = np.repeat(np.arange(Rr), k)
        cl = top.ravel()
        w = Sn[cr, cl]
        ok = w > 0
        cr, cl, w = cr[ok], cl[ok], w[ok]
        src, dst, thresh = ref.centroids[cr], live.centroids[cl], cfg.ransac_thresh * L
        if len(cr):
            max_tilt = cfg.max_tilt_deg if both_3d else None
            if canon is not None and max_tilt is None and kind != "upright3d":
                max_tilt = cfg.canonical_max_yaw_deg  # canonical frames are upright: a free rotation may not tip over either
            limits = dict(up=cfg.up_axis, max_tilt_deg=max_tilt, scale_bounds=cfg.scale_bounds if both_3d else None,
                          max_yaw_deg=None if canon is None else cfg.canonical_max_yaw_deg, yaw_reference=canon)
            fit = ransac_fit(kind, src, dst, w, cr, thresh, cfg.ransac_iters, rng, live_groups=cl,
                             hypotheses=None if canon is None else [canon],
                             hypothesis_margin=1.0 if canon is None else cfg.canonical_margin, **limits)
            # support = one-to-one inliers. Counting reference parts alone never rejects a model when there
            # are ten times more reference parts than live regions: they pile onto the same few regions.
            n_inl, support = fit.n_inliers, fit.score
            accept = fit.model is not None and n_inl >= cfg.min_inliers
            if accept and both_3d and cfg.chance_margin > 0:
                # a count alone does not reject either: with 200 parts against 22 regions a fit to shuffled
                # positions finds 5 to 12 one-to-one inliers. The fit has to beat that fit, on the same score.
                chance = chance_fit(kind, src, dst, w, cr, thresh, cfg.ransac_iters, rng, live_groups=cl, **limits).score
                accept = support > cfg.chance_margin * chance
            if accept:
                model, source = fit.model, "canonical" if fit.source == "hypothesis" else "ransac"
        if model is None and canon is not None:
            model, source = canon, "canonical"
            n_inl = len(one_to_one_inliers(canon, src, dst, w, cr, thresh, live_groups=cl))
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
    return MatchResult(assigned, conf, candidates, model, n_inl, L, S, pred, cfg, model_source=source,
                       support=support, chance_support=chance)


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
    """Recompute probabilities with a different temperature / null score (for calibration).

    The model, its inlier count and its source are carried over; ``p_not_visible`` is recomputed."""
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
    return MatchResult(assigned, conf, cands, res.model, res.n_inliers, res.scale, res.appearance, res.predicted, cfg,
                       model_source=res.model_source, support=res.support, chance_support=res.chance_support)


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
