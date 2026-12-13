"""Statistical analysis for Study 1 (RQ1/H1), Study 2 (RQ2/H2) and H3 (Section 6; month 11).

Models
------
* Continuous step measures (step time, recovery time; log-transformed): linear mixed model with a
  random intercept per participant and task as a fixed effect, ``log(y) ~ factor + task + (1|participant)``.
  Omnibus factor effect by likelihood-ratio test on ML fits; pairwise contrasts as Wald tests, Holm.
* Binary step measures (detected, wrong-part action): GEE logistic regression with exchangeable
  within-participant correlation and robust standard errors. When a level has no events (complete
  separation) the model is reported as not estimable and the participant-level test stands alone.
* Every measure also gets a participant-level robustness check: per-participant means per level,
  Friedman test (Kendall's W), pairwise Wilcoxon signed-rank tests, Holm.
* Questionnaires (trust, raw TLX; one per block): LMM and Friedman/Wilcoxon on the block factor.

Equivalent R code (lme4/glmer + emmeans, ARTool) is in docs/studies.md.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..util import dump_json, ensure_dir

STUDY1_KINDS = ["correct", "geo_small", "geo_large", "semantic", "gross"]
ERROR_KINDS = ["geo_small", "geo_large", "semantic", "gross"]
TECHNIQUES = ["plain", "confidence", "candidates", "reference", "confirm"]


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (n - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def _levels(d: pd.DataFrame, factor: str, order: list[str] | None) -> list[str]:
    present = list(pd.unique(d[factor].dropna()))
    if order:
        return [lv for lv in order if lv in present] + [lv for lv in present if lv not in order]
    return sorted(present)


def lmm(df: pd.DataFrame, y: str, factor: str, order: list[str] | None = None, covars=("task",), log: bool = True) -> dict | None:
    import statsmodels.formula.api as smf

    d = df[[y, factor, "participant", *[c for c in covars if c in df]]].copy()
    d[y] = pd.to_numeric(d[y], errors="coerce")
    d = d.dropna(subset=[y, factor])
    if log:
        d = d[d[y] > 0]
        d["_y"] = np.log(d[y])
    else:
        d["_y"] = d[y]
    levels = _levels(d, factor, order)
    if len(levels) < 2 or d["participant"].nunique() < 3:
        return None
    ref = levels[0]
    fac = f"C({factor}, Treatment('{ref}'))"
    cov = [f"C({c})" for c in covars if c in d and d[c].nunique() > 1]
    rhs_full = " + ".join([fac] + cov)
    rhs_red = " + ".join(cov) or "1"
    k = len(levels) - 1
    names = [f"{fac}[T.{lv}]" for lv in levels[1:]]
    base = {"model": f"log({y})" if log else y, "reference": ref, "n": int(len(d)),
            "n_participants": int(d["participant"].nunique())}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            full = smf.mixedlm(f"_y ~ {rhs_full}", d, groups=d["participant"]).fit(reml=False, method=["lbfgs", "bfgs", "nm"])
            red = smf.mixedlm(f"_y ~ {rhs_red}", d, groups=d["participant"]).fit(reml=False, method=["lbfgs", "bfgs", "nm"])
            if not (np.isfinite(full.llf) and np.isfinite(red.llf)):
                raise np.linalg.LinAlgError("non-finite likelihood")
            lr = max(0.0, 2 * (full.llf - red.llf))
            fe = full.fe_params
            V = full.cov_params().loc[fe.index, fe.index]
            omnibus = {"chi2": float(lr), "df": k, "p": float(stats.chi2.sf(lr, k)), "test": "likelihood ratio"}
            formula = f"~ {rhs_full} + (1|participant)"
        except Exception as e:  # noqa: BLE001  -- e.g. random-intercept variance at the boundary
            ols = smf.ols(f"_y ~ {rhs_full}", d).fit(cov_type="cluster",
                                                     cov_kwds={"groups": d["participant"].astype("category").cat.codes})
            fe = ols.params
            V = ols.cov_params()
            b = fe[names].values
            W = float(b @ np.linalg.solve(V.loc[names, names].values, b))
            omnibus = {"chi2": W, "df": k, "p": float(stats.chi2.sf(W, k)), "test": "Wald (cluster-robust)"}
            formula = f"~ {rhs_full} (OLS, participant-clustered SE; mixed model failed: {e})"
    return {**base, "formula": formula, "omnibus": omnibus,
            "effects": {lv: {"estimate": float(fe[n]), "ratio": float(np.exp(fe[n])) if log else None,
                             "se": float(np.sqrt(V.loc[n, n]))} for lv, n in zip(levels[1:], names)},
            "pairwise": _pairwise(levels, names, fe, V)}


def gee_logit(df: pd.DataFrame, y: str, factor: str, order: list[str] | None = None, covars=()) -> dict | None:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    d = df[[y, factor, "participant", *[c for c in covars if c in df]]].copy()
    d[y] = pd.to_numeric(d[y], errors="coerce")
    d = d.dropna(subset=[y, factor])
    levels = _levels(d, factor, order)
    if len(levels) < 2 or d["participant"].nunique() < 3:
        return None
    rates = d.groupby(factor)[y].mean()
    if (rates == 0).any() or (rates == 1).any():
        return {"not_estimable": "complete separation (a level with 0% or 100% events)",
                "rates": {k: float(v) for k, v in rates.items()}}
    ref = levels[0]
    fac = f"C({factor}, Treatment('{ref}'))"
    cov = [f"C({c})" for c in covars if c in d and d[c].nunique() > 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = smf.gee(f"{y} ~ {' + '.join([fac] + cov)}", groups="participant", data=d, family=sm.families.Binomial(),
                          cov_struct=sm.cov_struct.Exchangeable()).fit()
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)}
    names = [f"{fac}[T.{lv}]" for lv in levels[1:]]
    b = res.params[names].values
    V = res.cov_params().loc[names, names].values
    try:
        W = float(b @ np.linalg.solve(V, b))
    except np.linalg.LinAlgError:
        W = float("nan")
    return {"model": f"logit P({y})", "family": "GEE binomial, exchangeable", "reference": ref, "n": int(len(d)),
            "omnibus": {"wald_chi2": W, "df": len(names), "p": float(stats.chi2.sf(W, len(names))) if np.isfinite(W) else None},
            "effects": {lv: {"log_odds": float(res.params[n]), "odds_ratio": float(np.exp(res.params[n])),
                             "se": float(res.bse[n])} for lv, n in zip(levels[1:], names)},
            "pairwise": _pairwise(levels, names, res.params, res.cov_params()),
            "rates": {k: float(v) for k, v in rates.items()}}


def _pairwise(levels: list[str], names: list[str], params: pd.Series, V: pd.DataFrame) -> list[dict]:
    """All pairwise Wald contrasts between factor levels (treatment coding; reference has no coefficient)."""
    idx = dict(zip(levels[1:], names))
    keys = list(V.index)
    beta = params[keys].values
    Vm = V.values
    out, ps = [], []
    for i in range(len(levels)):
        for j in range(i + 1, len(levels)):
            a, b = levels[i], levels[j]
            c = np.zeros(len(keys))
            if a in idx:
                c[keys.index(idx[a])] -= 1.0
            if b in idx:
                c[keys.index(idx[b])] += 1.0
            est = float(c @ beta)
            se = float(np.sqrt(max(c @ Vm @ c, 1e-300)))
            z = est / se
            p = float(2 * stats.norm.sf(abs(z)))
            out.append({"a": a, "b": b, "estimate_b_minus_a": est, "se": se, "z": z, "p": p})
            ps.append(p)
    for row, padj in zip(out, holm(ps) if ps else []):
        row["p_holm"] = padj
    return out


def participant_level(df: pd.DataFrame, y: str, factor: str, order: list[str] | None = None) -> dict | None:
    d = df[[y, factor, "participant"]].copy()
    d[y] = pd.to_numeric(d[y], errors="coerce")
    d = d.dropna()
    pv = d.groupby(["participant", factor])[y].mean().unstack(factor)
    levels = [lv for lv in _levels(d, factor, order) if lv in pv.columns]
    pv = pv[levels].dropna()
    n, k = pv.shape
    if n < 3 or k < 2:
        return None
    res = {"n_participants": int(n), "means": {lv: float(pv[lv].mean()) for lv in levels},
           "sd": {lv: float(pv[lv].std(ddof=1)) for lv in levels}}
    if k >= 3:
        try:
            chi, p = stats.friedmanchisquare(*[pv[lv].values for lv in levels])
            res["friedman"] = {"chi2": float(chi), "df": k - 1, "p": float(p), "kendall_w": float(chi / (n * (k - 1)))}
        except ValueError as e:
            res["friedman"] = {"error": str(e)}
    pairs, ps = [], []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = levels[i], levels[j]
            diff = pv[b] - pv[a]
            if np.allclose(diff, 0):
                p = 1.0
                w = 0.0
            else:
                w, p = stats.wilcoxon(pv[a], pv[b], zero_method="zsplit")
            pairs.append({"a": a, "b": b, "median_diff_b_minus_a": float(np.median(diff)), "W": float(w), "p": float(p)})
            ps.append(float(p))
    for row, padj in zip(pairs, holm(ps)):
        row["p_holm"] = padj
    res["wilcoxon"] = pairs
    return res


def bootstrap_means(df: pd.DataFrame, y: str, factor: str, order: list[str] | None = None, n: int = 2000,
                    seed: int = 0) -> pd.DataFrame:
    """Participant-level means with 95% bootstrap CIs (resampling participants)."""
    d = df[[y, factor, "participant"]].copy()
    d[y] = pd.to_numeric(d[y], errors="coerce")
    d = d.dropna()
    pv = d.groupby(["participant", factor])[y].mean().unstack(factor)
    levels = [lv for lv in _levels(d, factor, order) if lv in pv.columns]
    rng = np.random.default_rng(seed)
    rows = []
    for lv in levels:
        x = pv[lv].dropna().values
        if len(x) == 0:
            continue
        bs = [np.mean(x[rng.integers(0, len(x), len(x))]) for _ in range(n)] if len(x) > 1 else [x[0]]
        rows.append({"level": lv, "mean": float(np.mean(x)), "lo": float(np.quantile(bs, 0.025)),
                     "hi": float(np.quantile(bs, 0.975)), "n": int(len(x))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834"]  # reference palette slots 1-2 (validated light-mode pair)


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
        ax.spines[s].set_linewidth(1)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def point_range(ax, table: pd.DataFrame, title: str, ylabel: str, color: str = SERIES[0], pct: bool = False):
    """One series per panel: dot (>=8 px, surface ring) + 2 px CI line; conditions on the x axis."""
    _style(ax)
    x = np.arange(len(table))
    scale = 100.0 if pct else 1.0
    for i, r in enumerate(table.itertuples()):
        ax.plot([i, i], [r.lo * scale, r.hi * scale], color=color, linewidth=2, solid_capstyle="round", zorder=2)
    ax.scatter(x, table["mean"] * scale, s=64, color=color, edgecolors=SURFACE, linewidths=2, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([str(lv).replace("_", " ") for lv in table["level"]], rotation=0, color=INK_2)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    if pct:
        ax.set_ylim(0, 100)
    ax.set_xlim(-0.5, len(table) - 0.5)


def figure(panels: list[tuple[pd.DataFrame, str, str, bool]], path: Path, title: str) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        from ..util import log

        log.warning("matplotlib is not importable (%s); skipping %s", e, path.name)
        return None
    panels = [p for p in panels if p[0] is not None and len(p[0])]
    if not panels:
        return None
    cols = 2
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 3.2 * rows), facecolor=SURFACE)
    axes = np.atleast_1d(axes).ravel()
    for ax, (tab, ttl, ylab, pct) in zip(axes, panels):
        point_range(ax, tab, ttl, ylab, pct=pct)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(title + "  (participant means, 95% bootstrap CI)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    fig.savefig(path.with_suffix(".svg"), facecolor=SURFACE)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- study analyses
def analyze_study1(trials: pd.DataFrame, blocks: pd.DataFrame, out: Path) -> dict:
    t = trials.copy()
    err = t[t["is_error"] == 1]
    res = {
        "step_time": {"lmm": lmm(t, "step_time", "kind", STUDY1_KINDS), "participant": participant_level(t, "step_time", "kind", STUDY1_KINDS)},
        "wrong_part_action": {"gee": gee_logit(t, "wrong_part_action", "kind", STUDY1_KINDS),
                              "participant": participant_level(t, "wrong_part_action", "kind", STUDY1_KINDS)},
        "detected": {"gee": gee_logit(err, "detected", "kind", ERROR_KINDS),
                     "participant": participant_level(err, "detected", "kind", ERROR_KINDS)},
        "recovery_time": {"lmm": lmm(err, "recovery_time", "kind", ERROR_KINDS),
                          "participant": participant_level(err, "recovery_time", "kind", ERROR_KINDS)},
        "aoi_switches": {"participant": participant_level(t, "aoi_switches", "kind", STUDY1_KINDS)},
        "trust": {"lmm": lmm(blocks, "trust", "condition", STUDY1_KINDS, log=False),
                  "participant": participant_level(blocks, "trust", "condition", STUDY1_KINDS)},
        "tlx_raw": {"lmm": lmm(blocks, "tlx_raw", "condition", STUDY1_KINDS, log=False),
                    "participant": participant_level(blocks, "tlx_raw", "condition", STUDY1_KINDS)},
    }
    res["H1"] = h1_checks(t)
    fig = figure([
        (bootstrap_means(err, "detected", "kind", ERROR_KINDS), "Errors detected", "% of error steps", True),
        (bootstrap_means(t, "wrong_part_action", "kind", STUDY1_KINDS), "Actions on the wrong part", "% of steps", True),
        (bootstrap_means(err, "recovery_time", "kind", ERROR_KINDS), "Recovery time", "seconds", False),
        (bootstrap_means(blocks, "trust", "condition", STUDY1_KINDS), "Trust after the block (Jian et al.)", "1-7", False),
    ], out / "study1.png", "Study 1: anchoring error type")
    res["figure"] = str(fig) if fig else None
    return res


def h1_checks(t: pd.DataFrame) -> dict:
    """Direct tests of H1's three claims on participant-level rates."""
    err = t[t["is_error"] == 1]
    det = err.groupby(["participant", "kind"])["detected"].mean().unstack()
    wrong = t.groupby(["participant", "kind"])["wrong_part_action"].mean().unstack()
    out = {}

    def paired(a: pd.Series, b: pd.Series, alternative: str):
        x = pd.concat([a, b], axis=1).dropna()
        if len(x) < 3 or np.allclose(x.iloc[:, 0], x.iloc[:, 1]):
            return None
        w, p = stats.wilcoxon(x.iloc[:, 0], x.iloc[:, 1], zero_method="zsplit", alternative=alternative)
        return {"n": int(len(x)), "median_a": float(x.iloc[:, 0].median()), "median_b": float(x.iloc[:, 1].median()),
                "W": float(w), "p_one_sided": float(p)}

    if {"geo_small", "correct"} <= set(wrong.columns):
        out["small_offsets_absorbed"] = {
            "detection_rate_geo_small": float(det["geo_small"].mean()) if "geo_small" in det else None,
            "wrong_part_geo_small_vs_correct": paired(wrong["geo_small"], wrong["correct"], "greater")}
    for other in ("geo_large", "gross"):
        if {"semantic", other} <= set(det.columns):
            out[f"semantic_less_detected_than_{other}"] = paired(det["semantic"], det[other], "less")
            out[f"semantic_more_wrong_actions_than_{other}"] = paired(wrong["semantic"], wrong[other], "greater")
    return out


def analyze_study2(trials: pd.DataFrame, blocks: pd.DataFrame, out: Path) -> dict:
    t = trials.copy()
    err = t[t["is_error"] == 1]
    sem = t[t["error_class"] == "semantic"]
    ok = t[t["is_error"] == 0]
    res = {
        "detected_semantic": {"gee": gee_logit(sem, "detected", "technique", TECHNIQUES),
                              "participant": participant_level(sem, "detected", "technique", TECHNIQUES)},
        "detected_any_error": {"gee": gee_logit(err, "detected", "technique", TECHNIQUES),
                               "participant": participant_level(err, "detected", "technique", TECHNIQUES)},
        "wrong_part_action_errors": {"participant": participant_level(err, "wrong_part_action", "technique", TECHNIQUES)},
        "step_time_correct": {"lmm": lmm(ok, "step_time", "technique", TECHNIQUES),
                              "participant": participant_level(ok, "step_time", "technique", TECHNIQUES)},
        "aoi_switches_correct": {"participant": participant_level(ok, "aoi_switches", "technique", TECHNIQUES)},
        "false_alarm": {"participant": participant_level(ok, "false_alarm", "technique", TECHNIQUES)},
        "trust": {"lmm": lmm(blocks, "trust", "condition", TECHNIQUES, log=False),
                  "participant": participant_level(blocks, "trust", "condition", TECHNIQUES)},
        "tlx_raw": {"lmm": lmm(blocks, "tlx_raw", "condition", TECHNIQUES, log=False),
                    "participant": participant_level(blocks, "tlx_raw", "condition", TECHNIQUES)},
        "technique_specific": {
            "reference_dwell_s": float(t.loc[t["technique"] == "reference", "dwell_reference"].astype(float).mean())
            if (t["technique"] == "reference").any() else None,
            "confirm": _confirm_stats(t[t["technique"] == "confirm"]),
        },
    }
    fig = figure([
        (bootstrap_means(sem, "detected", "technique", TECHNIQUES), "Semantic errors detected", "% of semantic-error steps", True),
        (bootstrap_means(ok, "step_time", "technique", TECHNIQUES), "Step time when the anchor is correct", "seconds", False),
        (bootstrap_means(ok, "aoi_switches", "technique", TECHNIQUES), "Gaze switches when the anchor is correct", "per step", False),
        (bootstrap_means(blocks, "trust", "condition", TECHNIQUES), "Trust after the block (Jian et al.)", "1-7", False),
    ], out / "study2.png", "Study 2: uncertainty communication")
    res["figure"] = str(fig) if fig else None
    return res


def _confirm_stats(c: pd.DataFrame) -> dict | None:
    if c.empty:
        return None
    shown = c[c["confirm_shown"].astype(float) > 0]
    if shown.empty:
        return {"prompts": 0}
    err = shown[shown["is_error"] == 1]
    okk = shown[shown["is_error"] == 0]
    return {"prompts": int(len(shown)),
            "overridden_when_wrong": float(err["confirm_overridden"].astype(float).mean()) if len(err) else None,
            "accepted_when_correct": float(okk["confirm_accepted"].astype(float).mean()) if len(okk) else None}


def analyze_h3(trials: pd.DataFrame | None, eval_records: list[dict] | None) -> dict:
    """H3: placement IoU predicts correspondence accuracy (system evaluation) but not detection/trust (studies)."""
    from ..evaluation.metrics import point_biserial

    out = {}
    if eval_records:
        for m in sorted({r["method"] for r in eval_records}):
            rs = [r for r in eval_records if r["method"] == m and r.get("gt_visible") and np.isfinite(r.get("placement_iou", np.nan))]
            if rs:
                on_part = [r["error_class"] in ("correct", "geometric") for r in rs]
                out[f"eval_{m}_iou_vs_correct_part"] = point_biserial(on_part, [r["placement_iou"] for r in rs])
    if trials is not None and not trials.empty:
        err = trials[trials["is_error"] == 1].copy()
        err["placement_iou"] = pd.to_numeric(err["placement_iou"], errors="coerce")
        if err["placement_iou"].nunique() > 2:
            out["study_iou_vs_detection"] = gee_logit(err.assign(iou_bin=pd.qcut(err["placement_iou"], 3, duplicates="drop").astype(str)),
                                                      "detected", "iou_bin")
        else:
            out["study_iou_vs_detection"] = {"note": "placement IoU takes only 0/1 values with injected errors (same part or "
                                                     "not); H3's study-side test needs the live-pipeline condition."}
    return out


def report_markdown(name: str, res: dict) -> str:
    lines = [f"# {name}", ""]
    for measure, r in res.items():
        if measure in ("figure", "H1", "technique_specific") or not isinstance(r, dict):
            continue
        lines.append(f"## {measure.replace('_', ' ')}")
        pl = r.get("participant")
        if pl:
            lines.append("| level | mean | sd |")
            lines.append("|---|---|---|")
            for lv, mu in pl["means"].items():
                lines.append(f"| {lv} | {mu:.3f} | {pl['sd'][lv]:.3f} |")
            if "friedman" in pl and "p" in pl["friedman"]:
                f = pl["friedman"]
                lines.append(f"\nFriedman chi2({f['df']}) = {f['chi2']:.2f}, p = {f['p']:.4f}, Kendall's W = {f['kendall_w']:.2f}")
            sig = [w for w in pl.get("wilcoxon", []) if w["p_holm"] < 0.05]
            if sig:
                lines.append("Pairwise Wilcoxon (Holm) p < .05: " + "; ".join(f"{w['a']} vs {w['b']} (p = {w['p_holm']:.4f})" for w in sig))
        for key in ("lmm", "gee"):
            mres = r.get(key)
            if not mres:
                continue
            if "omnibus" in mres:
                o = mres["omnibus"]
                stat = o.get("chi2", o.get("wald_chi2"))
                pv = o.get("p")
                lines.append(f"\n{key.upper()} {mres.get('model')} (reference {mres.get('reference')}): chi2({o['df']}) = "
                             f"{stat:.2f}, p = {pv:.4f}" if pv is not None else f"\n{key.upper()}: omnibus not available")
            else:
                lines.append(f"\n{key.upper()}: {mres.get('not_estimable') or mres.get('error') or 'not fitted'}")
        lines.append("")
    if "H1" in res:
        lines += ["## H1 checks", "```", _fmt(res["H1"]), "```", ""]
    if "technique_specific" in res:
        lines += ["## Technique-specific measures", "```", _fmt(res["technique_specific"]), "```", ""]
    if res.get("figure"):
        lines.append(f"![{name}]({Path(res['figure']).name})")
    return "\n".join(lines) + "\n"


def _fmt(obj) -> str:
    import json

    return json.dumps(obj, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))


def analyze(results_dir: str | Path, study: str, eval_records_path: str | Path | None = None) -> dict:
    results_dir = Path(results_dir)
    out = ensure_dir(results_dir)
    trials = pd.read_csv(results_dir / "trials.csv")
    blocks = pd.read_csv(results_dir / "blocks.csv")
    for c in ("participant", "kind", "condition", "technique", "task", "error_class"):
        if c in trials:
            trials[c] = trials[c].astype(str)
        if c in blocks:
            blocks[c] = blocks[c].astype(str)
    if study == "study1":
        res = analyze_study1(trials, blocks, out)
    elif study == "study2":
        res = analyze_study2(trials, blocks, out)
    else:
        raise ValueError(study)
    recs = None
    if eval_records_path:
        import json

        with open(eval_records_path, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
    res["H3"] = analyze_h3(trials, recs)
    dump_json(res, out / f"{study}_analysis.json")
    (out / f"{study}_report.md").write_text(report_markdown(f"{study} analysis", res), encoding="utf-8")
    return res
