"""Merging over-split lifted parts: the co-membership evidence, the grouping rules, the rebuilt part map,
and guidance anchors that must not move."""
import copy
import shutil
from pathlib import Path

import numpy as np
import pytest

from cwar.io.cameras import Camera
from cwar.io.ply import load_gaussians_ply
from cwar.lifting.lift import LiftConfig, Lifter, View, fit_pca, match_to_ground_truth
from cwar.lifting.merge import (MergeConfig, _agglomerate, add_evidence, comembership_evidence, complete_groups,
                                contact_counts, merge_groups, merge_instance, merge_partmap, pair_counts,
                                part_geometry, partmap_stamp, remap_guidance)
from cwar.lifting.parts import Part, PartMap
from cwar.pipeline import anchor_position, author_guidance, build_views, export_web
from cwar.transfer.matching import MatchConfig, match
from cwar.transfer.placement import place_anchors
from cwar.transfer.regions import RegionSet, reference_regions


# ----------------------------------------------------------------------------- 1. the evidence
def _scene_labels():
    """Body (part 0), two buttons (1, 2), a knob lifted as two halves (3, 4) and a back panel (5)."""
    z = np.r_[np.repeat(0, 40), np.repeat([1, 2, 3, 4, 5], 10), np.full(5, -1)]
    body, a, b, k1, k2, back, loose = (slice(0, 40), slice(40, 50), slice(50, 60), slice(60, 70), slice(70, 80),
                                       slice(80, 90), slice(90, 95))
    L = np.full((10, len(z)), -1, np.int16)
    for v in (0, 1):  # wide views: one mask swallows the whole front
        L[v, :80] = 1
        L[v, loose] = 1  # unassigned Gaussians carry labels too and must not count
    for v in range(2, 8):  # close views: every part has its own mask
        L[v, body], L[v, a], L[v, b] = 1, 2, 3
        L[v, k1] = 4
        L[v, k2] = 4 if v < 6 else 5  # the knob is one mask in four views, cut in two in the last two
    L[6, b] = 0  # button B: observed, but only 4 of its 10 Gaussians labelled -> no mask holds it
    L[6, 50:54] = 3
    L[7, a] = -1  # button A: a sliver of 2 Gaussians past an occluder -> not observed
    L[7, 40:42] = 2
    for v in (8, 9):  # back views: the panel and half of the body
        L[v, 0:20] = 2
        L[v, back] = 1
    return L, z


def test_comembership_counts_follow_the_definition():
    L, z = _scene_labels()
    share, coobs, sep = comembership_evidence(L, z, 6, min_gaussians=4, min_frac=0.3, majority=0.5)
    assert share.dtype == np.float32 and coobs.dtype == np.int32 and sep.dtype == np.int32
    for M in (share, coobs, sep):
        assert M.shape == (6, 6) and np.array_equal(M, M.T) and not np.diag(M).any()
    together = np.rint(share * coobs).astype(int)

    def pair(p, q):
        return int(together[p, q]), int(sep[p, q]), int(coobs[p, q])

    # the swallowing mask puts a button and the body together in 2 views only; they are apart in the close ones
    assert pair(0, 1) == (2, 5, 7)  # view 7 does not observe button A
    assert pair(0, 2) == (2, 6, 8)  # view 6: no mask holds button B, but the body's mask leaves it out
    assert pair(1, 2) == (2, 5, 7)  # ... and so does button A's
    assert share[0, 1] == pytest.approx(2 / 7)
    # the two halves of the knob share a mask in 6 of the 8 views that see them
    assert pair(3, 4) == (6, 2, 8)
    assert share[3, 4] == pytest.approx(0.75)
    assert pair(0, 3) == (2, 6, 8)
    # never observed together: zeros, not NaN, and no evidence for a merge
    assert pair(1, 5) == (0, 0, 0) and share[1, 5] == 0.0
    assert pair(0, 5) == (0, 2, 2)
    assert np.isfinite(share).all() and share.min() >= 0 and share.max() <= 1
    assert ((together + sep) <= coobs).all()


def test_a_mask_must_hold_more_than_half_and_the_part_must_be_seen_enough():
    z = np.repeat([0, 1], 10)
    L = np.zeros((1, 20), np.int16)
    L[0, :5] = 1  # exactly half of part 0: not held
    L[0, 10:] = 1
    share, coobs, sep = comembership_evidence(L, z, 2, min_gaussians=4, min_frac=0.2)
    assert coobs[0, 1] == 1 and share[0, 1] == 0 and sep[0, 1] == 0
    L[0, 5] = 1  # 6 of 10
    assert comembership_evidence(L, z, 2, min_gaussians=4, min_frac=0.2)[0][0, 1] == 1.0
    L[0, :7] = -1  # only 3 Gaussians of part 0 are observed: below min_gaussians
    assert comembership_evidence(L, z, 2, min_gaussians=4, min_frac=0.2)[1][0, 1] == 0
    # empty inputs
    for M in comembership_evidence(np.zeros((0, 20), np.int16), z, 2):
        assert M.shape == (2, 2) and not M.any()
    assert comembership_evidence(L, np.full(20, -1), 0)[0].shape == (0, 0)


def _counts(labels, z, n_parts, **kw):
    share, coobs, sep = comembership_evidence(labels, z, n_parts, **kw)
    return np.rint(share * coobs).astype(int), sep.astype(int), coobs.astype(int)


def _brute_evidence(labels, z, P, min_gaussians, min_frac, majority, apart):
    """The definition in the docstring of comembership_evidence, pair by pair."""
    T, S, C = (np.zeros((P, P), int) for _ in range(3))
    ever = (labels >= 0).any(0)
    for lab in labels:
        def count(p, m):
            return int(((z == p) & (lab == m)).sum())

        obs = [int(((z == p) & (lab >= 0)).sum()) for p in range(P)]
        seen = [obs[p] >= max(min_gaussians, 1) for p in range(P)]
        well = [seen[p] and obs[p] >= min_frac * int(((z == p) & ever).sum()) for p in range(P)]
        holder = {}
        for p in range(P):
            masks = sorted(set(lab[(z == p) & (lab > 0)].tolist()))
            if well[p] and masks:
                m = max(masks, key=lambda m: (count(p, m), -m))  # the largest mask, the smaller id on a tie
                if count(p, m) > majority * obs[p]:
                    holder[p] = m
        for p in range(P):
            for q in range(p + 1, P):
                if not (seen[p] and seen[q] and (well[p] or well[q])):
                    continue
                C[p, q] += 1
                together = False
                apart_ = p in holder and q in holder and holder[p] != holder[q]
                for a, b in ((p, q), (q, p)):
                    if a in holder:
                        covered = count(b, holder[a]) / obs[b]
                        together |= covered > majority
                        apart_ |= covered < apart
                T[p, q] += together
                S[p, q] += apart_ and not together
    return T + T.T, S + S.T, C + C.T


def test_evidence_matches_the_definition_on_random_labels():
    rng = np.random.default_rng(0)
    for _ in range(200):
        P, N, K = int(rng.integers(1, 7)), int(rng.integers(5, 80)), int(rng.integers(1, 9))
        z = rng.integers(-1, P, N)
        labels = rng.integers(-1, int(rng.integers(1, 6)), (K, N)).astype(np.int16)
        if rng.random() < 0.3:
            labels[rng.integers(0, K)] = -1
        kw = dict(min_gaussians=int(rng.integers(1, 6)), min_frac=float(rng.choice([0.0, 0.2, 0.5])),
                  majority=float(rng.choice([0.5, 0.7])), apart=float(rng.choice([0.1, 0.2, 0.4])))
        T, S, C = _counts(labels, z, P, **kw)
        bT, bS, bC = _brute_evidence(labels, z, P, **kw)
        assert np.array_equal(T, bT) and np.array_equal(S, bS) and np.array_equal(C, bC), kw
        assert ((T + S) <= C).all()


def _body_and_buttons(wide: int, close: str, views: int = 15):
    """A body of 1000 Gaussians and four buttons of 20. `wide` views show everything under one mask; the others
    are close views in which every button is seen whole and the body as `close` says."""
    z = np.r_[np.zeros(1000, int), np.repeat([1, 2, 3, 4], 20)]
    L = np.full((views, len(z)), -1, np.int16)
    L[:wide] = 1
    for v in range(wide, views):
        for b in range(4):
            L[v, 1000 + 20 * b:1020 + 20 * b] = 2 + b
        start = (v - wide) * 60
        if close == "patch":  # a tenth of the body, under a mask of its own
            L[v, start:start + 100] = 1
        elif close == "cut":  # the whole body, cut into four masks of a quarter each
            L[v, :1000] = np.repeat([10, 11, 12, 13], 250)
        elif close == "panel":  # a tenth of the body, and one mask over it and the buttons
            L[v, start:start + 100] = 1
            L[v, 1000:] = 1
        elif close == "bare":  # a tenth of the body under its mask, the buttons seen but not segmented
            L[v, start:start + 100] = 1
            L[v, 1000:] = 0
        elif close == "bleed":  # the first button's mask also covers 30 of the 100 body Gaussians in view
            L[v, start:start + 100] = 1
            L[v, start:start + 30] = 2
    return L, z


def _evidence_map(L, z, P, **names) -> PartMap:
    share, coobs, sep = comembership_evidence(L, z, P)  # the Lifter's settings
    sizes = np.bincount(z[z >= 0], minlength=P).tolist()
    return _toy(np.rint(share * coobs), sep, coobs=coobs, sizes=sizes, **names)


def test_a_body_seen_only_in_part_is_still_kept_apart_from_the_buttons():
    """The failure the evidence must not have: a few wide views in which one mask swallows the front, and
    close views that give every button its own mask but never show enough of the body to count it."""
    cfg = LiftConfig()
    lifter_settings = (cfg.comember_min_gaussians, cfg.comember_min_frac, cfg.comember_majority, cfg.comember_apart)
    assert lifter_settings == (8, 0.2, 0.5, 0.2), "the scenes below are built for the defaults"
    alone = [[0], [1], [2], [3], [4]]
    for close, wide in (("patch", 3), ("cut", 4)):
        L, z = _body_and_buttons(wide, close)
        T, S, C = _counts(L, z, 5)
        assert (T[0, 1:] == wide).all() and (S[0, 1:] == 15 - wide).all() and (C[0, 1:] == 15).all(), close
        assert T[1, 2] == wide and S[1, 2] == 15 - wide and C[1, 2] == 15
        pm = _evidence_map(L, z, 5)
        assert merge_groups(pm) == alone, close
        loose = MergeConfig(require_contact=False, named_max_ratio=None, min_pair_agreement=None)
        assert merge_groups(pm, loose) == alone
        assert merge_groups(_evidence_map(L, z, 5, names=["body", "", "", "", ""])) == alone
    # buttons that the close views see but do not segment: nothing separates them from the patch of body, and
    # three shared views out of fifteen are not enough
    L, z = _body_and_buttons(3, "bare")
    T, S, C = _counts(L, z, 5)
    assert T[0, 1] == 3 and S[0, 1] == 0 and C[0, 1] == 15
    pm = _evidence_map(L, z, 5)
    assert merge_groups(pm) == alone
    assert merge_groups(pm, MergeConfig(min_view_share=0.1)) == [[0, 1, 2, 3, 4]]  # it is that threshold which acts
    # a mask over the panel in every close view is the same evidence as the wide views: one part
    L, z = _body_and_buttons(3, "panel")
    T, S, C = _counts(L, z, 5)
    assert T[0, 1] == 15 and S[0, 1] == 0 and T[1, 2] == 15
    assert merge_groups(_evidence_map(L, z, 5)) == [[0, 1, 2, 3, 4]]
    # a mask that holds a button and covers a middling share of what is seen of the body decides nothing
    L, z = _body_and_buttons(3, "bleed")
    T, S, C = _counts(L, z, 5)
    assert (T[0, 1], S[0, 1], C[0, 1]) == (3, 0, 15) and (T[0, 2], S[0, 2], C[0, 2]) == (3, 12, 15)


# ----------------------------------------------------------------------------- 2. grouping rules
def _toy(together, separated, names=None, sizes=None, contact=None, centers=None, coobs=None) -> PartMap:
    T, S = np.asarray(together, float), np.asarray(separated, float)
    T, S = np.maximum(T, T.T), np.maximum(S, S.T)
    P = len(T)
    C = T + S if coobs is None else np.asarray(coobs, float)
    sizes = [20] * P if sizes is None else sizes
    names = [""] * P if names is None else names
    centers = [[0.02 * i, 0.0, 0.0] for i in range(P)] if centers is None else centers
    contact = np.ones((P, P), int) - np.eye(P, dtype=int) if contact is None else np.asarray(contact)
    rng = np.random.default_rng(0)
    D = rng.normal(size=(P, 8))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    parts = [Part(id=i, name=names[i], concept=names[i], label=names[i], n_gaussians=sizes[i], centroid=list(centers[i]),
                  box_center=list(centers[i]), box_half=[0.01, 0.01, 0.01], n_views=3 + i) for i in range(P)]
    return PartMap(parts=parts, gaussian_part=np.repeat(np.arange(P), sizes).astype(np.int32),
                   adjacency=(contact > 0).astype(np.float32), contact=contact.astype(np.int32),
                   descriptors=D.astype(np.float32),
                   comembership=(T / np.maximum(C, 1)).astype(np.float32), coobserved=C.astype(np.int32),
                   coseparated=S.astype(np.int32))


def _upper(P, entries):
    M = np.zeros((P, P))
    for (i, j), v in entries.items():
        M[i, j] = M[j, i] = v
    return M


def test_hand_made_scene_merges_the_knob_and_nothing_else():
    L, z = _scene_labels()
    share, coobs, sep = comembership_evidence(L, z, 6, min_gaussians=4, min_frac=0.3)
    pm = _toy(np.rint(share * coobs), sep, coobs=coobs, sizes=[40, 10, 10, 10, 10, 10])
    assert merge_groups(pm) == [[0], [1], [2], [3, 4], [5]]
    # even with every threshold on contact, size and names out of the way
    assert merge_groups(pm, MergeConfig(require_contact=False, named_max_ratio=None)) == [[0], [1], [2], [3, 4], [5]]


def test_a_chain_does_not_merge_parts_the_masks_keep_apart():
    T = _upper(3, {(0, 1): 6, (1, 2): 6})
    S = _upper(3, {(0, 2): 6})
    assert merge_groups(_toy(T, S)) == [[0, 1], [2]]
    # the ends share a mask now and then (3 of 15 views): still apart, although the mean over the two cross
    # pairs of {0, 1} and 2 is 0.6 and would pass with a lower threshold
    T = _upper(3, {(0, 1): 6, (1, 2): 6, (0, 2): 3})
    S = _upper(3, {(0, 2): 12})
    assert merge_groups(_toy(T, S)) == [[0, 1], [2]]
    assert merge_groups(_toy(T, S), MergeConfig(min_comembership=0.6)) == [[0, 1], [2]]
    assert merge_groups(_toy(T, S), MergeConfig(min_comembership=0.6, min_pair_agreement=None)) == [[0, 1, 2]]
    assert merge_groups(_toy(T, S), MergeConfig(min_comembership=0.6, min_pair_agreement=0.2)) == [[0, 1, 2]]
    # one pair's long run of shared masks does not outvote the pair that is seen apart
    T = _upper(3, {(0, 1): 6, (1, 2): 30})
    S = _upper(3, {(0, 2): 3})
    assert merge_groups(_toy(T, S)) == [[0], [1, 2]]
    # no evidence between the ends (never co-observed) is not evidence against
    T = _upper(3, {(0, 1): 6, (1, 2): 6})
    assert merge_groups(_toy(T, np.zeros((3, 3)))) == [[0, 1, 2]]
    # ... but two deciding views are too few to count at all
    assert merge_groups(_toy(_upper(2, {(0, 1): 2}), np.zeros((2, 2)))) == [[0], [1]]


def _hub(k: int, buttons: int) -> PartMap:
    """A body lifted in k pieces that always share a mask, and buttons that each share a mask with every body
    piece in the 6 views that decide, but never with another button (20 views apart)."""
    P = k + buttons
    T = {(i, j): 20 for i in range(k) for j in range(i + 1, k)}
    T.update({(i, b): 6 for i in range(k) for b in range(k, P)})
    S = {(a, b): 20 for a in range(k, P) for b in range(a + 1, P)}
    return _toy(_upper(P, T), _upper(P, S))


@pytest.mark.parametrize("k,buttons", [(2, 3), (6, 5), (12, 8)])
def test_a_body_in_many_pieces_does_not_collect_the_buttons(k, buttons):
    """With the mean alone, k agreeing body pieces outvote every button already in the group."""
    pm = _hub(k, buttons)
    groups = merge_groups(pm)
    body = next(grp for grp in groups if 0 in grp)
    assert set(range(k)) <= set(body), "the body pieces belong together"
    for grp in groups:
        assert sum(i >= k for i in grp) <= 1, f"two buttons that never share a mask are in one part: {grp}"
    assert len(groups) >= buttons
    # what the check prevents
    loose = merge_groups(pm, MergeConfig(min_pair_agreement=None))
    assert max(sum(i >= k for i in grp) for grp in loose) >= 2
    # named buttons (the usual case on a real map) are out of reach of an unnamed body altogether
    named = _hub(k, buttons)
    for p in named.parts[k:]:
        p.name = p.concept = p.label = f"button_{p.id}"
    for p in named.parts[:k]:
        p.n_gaussians = 400
    assert merge_groups(named) == [list(range(k))] + [[b] for b in range(k, k + buttons)]


def test_the_merge_does_not_undo_the_lifters_split_check():
    """The lifter cuts a part in two when masks divide it in 40% of its views; the halves then agree in 60%."""
    assert LiftConfig().split_min_frac == 0.4 and MergeConfig().min_comembership > 1 - LiftConfig().split_min_frac
    for together, apart in ((6, 4), (9, 6), (60, 40)):
        pm = _toy(_upper(2, {(0, 1): together}), _upper(2, {(0, 1): apart}))
        assert merge_groups(pm) == [[0], [1]]
        assert merge_groups(pm, MergeConfig(min_comembership=0.6)) == [[0, 1]]  # the threshold is inclusive
    assert merge_groups(_toy(_upper(2, {(0, 1): 13}), _upper(2, {(0, 1): 7}))) == [[0, 1]]
    # a piece at 0.6 with each of three merged pieces: the mean is 0.6 whatever the float sum says
    T = _upper(4, {(0, 1): 20, (0, 2): 20, (1, 2): 20, (0, 3): 6, (1, 3): 6, (2, 3): 6})
    S = _upper(4, {(0, 3): 4, (1, 3): 4, (2, 3): 4})
    assert merge_groups(_toy(T, S)) == [[0, 1, 2], [3]]
    assert merge_groups(_toy(T, S), MergeConfig(min_comembership=0.6)) == [[0, 1, 2, 3]]


def test_few_deciding_views_among_many_do_not_merge():
    T, S = _upper(2, {(0, 1): 3}), np.zeros((2, 2))
    pm = _toy(T, S, coobs=_upper(2, {(0, 1): 20}))  # together in 3 views, no mask on one of them in 17
    assert merge_groups(pm) == [[0], [1]]
    assert merge_groups(pm, MergeConfig(min_view_share=0.1)) == [[0, 1]]


def test_contact_is_required_unless_switched_off():
    T, S = _upper(2, {(0, 1): 8}), np.zeros((2, 2))
    far = _toy(T, S, contact=np.zeros((2, 2), int), centers=[[0, 0, 0], [0.5, 0, 0]])
    assert merge_groups(far) == [[0], [1]]
    assert merge_groups(far, MergeConfig(require_contact=False)) == [[0, 1]]
    near = _toy(T, S, contact=np.zeros((2, 2), int), centers=[[0, 0, 0], [0.03, 0, 0]])  # boxes 1 cm apart, 3.5 cm across
    assert merge_groups(near) == [[0, 1]]
    assert merge_groups(near, MergeConfig(contact_gap=0.0)) == [[0], [1]]


def test_names_are_never_mixed_and_one_name_is_kept():
    T, S = _upper(3, {(0, 1): 8, (0, 2): 8, (1, 2): 8}), np.zeros((3, 3))
    pm = _toy(T, S, names=["brew_button", "power_button", ""])
    groups = merge_groups(pm)
    assert sorted(len(g) for g in groups) == [1, 2] and [0, 1] not in groups and [0, 1, 2] not in groups
    merged, mapping = merge_partmap(pm, groups)
    assert sorted(p.name for p in merged.parts) == ["brew_button", "power_button"]
    assert mapping[0] != mapping[1]
    with pytest.raises(ValueError, match="differently named"):
        merge_partmap(pm, [[0, 1]])
    assert merge_groups(pm, MergeConfig(names="freeze")) == [[0], [1], [2]]
    # one named member: the group carries its name, concept and label, whichever piece is the largest
    one = _toy(T, S, names=["", "", "knob"], sizes=[60, 30, 10])
    merged, mapping = merge_partmap(one, merge_groups(one))
    assert merged.n_parts == 1 and merged.parts[0].name == "knob" and merged.parts[0].label == "knob"
    assert merged.parts[0].n_gaussians == 100 and list(mapping) == [0, 0, 0]


def test_a_named_button_does_not_swallow_the_body():
    T, S = _upper(2, {(0, 1): 20}), np.zeros((2, 2))
    pm = _toy(T, S, names=["", "brew_button"], sizes=[900, 30])
    groups, blocked = _agglomerate(pm, MergeConfig())
    assert groups == [[0], [1]]
    assert len(blocked) == 1 and blocked[0]["name"] == "brew_button" and blocked[0]["not_merged"] == [0]
    assert merge_groups(pm, MergeConfig(named_max_ratio=None)) == [[0, 1]]
    # an unnamed piece of comparable size is taken in, and so is anything by a large named part
    assert merge_groups(_toy(T, S, names=["", "knob"], sizes=[90, 30])) == [[0, 1]]
    assert merge_groups(_toy(T, S, names=["body", ""], sizes=[900, 30])) == [[0, 1]]


def test_group_size_and_target_stop_the_merging_and_it_is_deterministic():
    P = 6
    T = np.full((P, P), 9.0) - 9.0 * np.eye(P)
    pm = _toy(T, np.zeros((P, P)))
    assert merge_groups(pm) == [list(range(P))]
    capped = merge_groups(pm, MergeConfig(max_group_size=2))
    assert max(len(g) for g in capped) == 2 and sorted(i for g in capped for i in g) == list(range(P))
    assert len(merge_groups(pm, MergeConfig(target_parts=3))) == 3
    assert merge_groups(pm, MergeConfig(max_group_size=2)) == capped
    with pytest.raises(ValueError, match="no co-membership evidence"):
        merge_groups(PartMap(parts=pm.parts, gaussian_part=pm.gaussian_part, adjacency=pm.adjacency, contact=pm.contact,
                             descriptors=pm.descriptors))
    assert complete_groups(4, [[3, 1]]) == [[0], [1, 3], [2]]
    with pytest.raises(ValueError):
        complete_groups(4, [[1, 2], [2, 3]])


# ----------------------------------------------------------------------------- 3. over-split and recover
@pytest.fixture(scope="module")
def oversplit(tiny_data):
    """The lifted tiny reference with its four largest parts cut into three touching pieces each, the
    evidence recomputed for the pieces from the same per-view masks."""
    ref = tiny_data["ref"]
    pm: PartMap = tiny_data["partmap"]
    g = load_gaussians_ply(ref / "splat.ply")
    from cwar.perception.features import build_extractor

    views, _ = build_views(ref, "train", "gt", build_extractor("handcrafted", "cpu"), "cpu")
    lifter = Lifter(g, LiftConfig(min_part_gaussians=8, min_view_pixels=4), device="cpu")
    pca = fit_pca([v.feat_grid for v in views], lifter.cfg.gaussian_feature_dim)
    labels, _, feats = lifter.votes(views, pca)
    z0 = pm.gaussian_part.astype(np.int64)
    z = z0.copy()
    origin = list(range(pm.n_parts))  # piece -> lifted part it was cut from
    cut = [p.id for p in sorted(pm.parts, key=lambda p: -p.n_gaussians)[:4]]
    for pid in cut:
        idx = np.nonzero(z0 == pid)[0]
        axis = int(np.argmax(pm.parts[pid].box_half))
        x = g.means[idx, axis]
        t1, t2 = np.quantile(x, [1 / 3, 2 / 3])
        for sel in (idx[(x > t1) & (x <= t2)], idx[x > t2]):
            z[sel] = len(origin)
            origin.append(pid)
    split = lifter.build_parts(z, views, feats, pm.feature, pca)
    evidence = lifter.merge_evidence(split.gaussian_part, labels, split.n_parts)
    split.comembership, split.coobserved, split.coseparated = evidence
    split.meta = copy.deepcopy(pm.meta)
    for p in split.parts:  # the hand name sits on one piece only: for cut parts, on the last piece
        src = pm.parts[origin[p.id]]
        last = max(i for i, o in enumerate(origin) if o == src.id)
        if p.id == last:
            p.name, p.concept, p.label = src.name, src.concept, src.label
    return {"ref": ref, "g": g, "pm": pm, "split": split, "origin": np.array(origin), "cut": cut, "labels": labels,
            "lifter": lifter, "views": views}


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    if not np.array_equal(a >= 0, b >= 0):
        return False
    pairs = np.unique(np.stack([a[a >= 0], b[a >= 0]], 1), axis=0)
    return len(pairs) == len(np.unique(pairs[:, 0])) == len(np.unique(pairs[:, 1]))


def test_lift_records_evidence_without_touching_the_partition(tiny_data, oversplit):
    pm: PartMap = tiny_data["partmap"]
    P = pm.n_parts
    assert pm.comembership.shape == pm.coobserved.shape == pm.coseparated.shape == (P, P)
    T, S, C = pair_counts(pm)
    assert np.array_equal(C, C.T) and np.array_equal(T, T.T) and not np.diag(C).any()
    assert ((T + S) <= C).all() and (C > 0).any()
    # the stored evidence is that of the final partition under the voted masks
    again = oversplit["lifter"].merge_evidence(pm.gaussian_part, oversplit["labels"], P)
    for got, want in zip(again, (pm.comembership, pm.coobserved, pm.coseparated)):
        assert np.array_equal(got, want)
    assert {"adjacency_radius", "min_contact"} <= set(pm.meta["lifting"])
    assert pm.meta["merge_evidence"] == oversplit["lifter"].evidence_settings()
    # the lifted parts are what the existing lifting test expects
    assert pm.meta["gt_eval"]["mean_best_iou"] > 0.55 and pm.meta["gt_eval"]["n_named"] >= 8


def test_oversplit_parts_are_recovered(oversplit):
    pm, split, origin, g = oversplit["pm"], oversplit["split"], oversplit["origin"], oversplit["g"]
    assert split.n_parts == pm.n_parts + 8
    groups = merge_groups(split)
    merged, mapping = merge_partmap(split, groups, g.means, g.opacities())
    # exactly the pieces of each lifted part come together again: the original partition, nothing more
    want = sorted(sorted(np.nonzero(origin == pid)[0].tolist()) for pid in range(pm.n_parts))
    assert groups == want
    assert _same_partition(merged.gaussian_part, pm.gaussian_part) and merged.n_parts == pm.n_parts
    assert not _same_partition(split.gaussian_part, pm.gaussian_part)
    for pid in oversplit["cut"]:  # the three pieces of every cut part are one part again
        assert len(set(mapping[origin == pid])) == 1
    assert merge_groups(pm) == [[i] for i in range(pm.n_parts)], "the lifted map itself has nothing to merge"
    # names: every hand name survives, on the part that holds the named piece, and none is on two parts
    names = [p.name for p in split.parts if p.name]
    assert sorted(p.name for p in merged.parts if p.name) == sorted(names)
    for p in split.parts:
        if p.name:
            assert merged.parts[mapping[p.id]].name == p.name
    # a merged part gets the boxes the Lifter gave the same Gaussians when it lifted them as one part
    for pid in oversplit["cut"]:
        new, old = merged.parts[mapping[np.nonzero(origin == pid)[0][0]]], pm.parts[pid]
        assert new.n_gaussians == old.n_gaussians
        for f in ("centroid", "box_center", "box_half", "obb_center", "obb_half"):
            assert np.allclose(getattr(new, f), getattr(old, f), atol=1e-9), f
        assert float(np.dot(merged.descriptors[new.id], pm.descriptors[pid])) > 0.9
        assert new.n_views <= old.n_views


def test_differently_named_pieces_stay_apart(oversplit):
    split, origin, g = copy.deepcopy(oversplit["split"]), oversplit["origin"], oversplit["g"]
    pid = oversplit["cut"][0]
    pieces = np.nonzero(origin == pid)[0]
    for p in split.parts:
        if p.id in pieces:
            p.name = p.concept = p.label = ""
    split.parts[pieces[0]].name = "left_half"
    split.parts[pieces[2]].name = "right_half"
    groups = merge_groups(split)
    merged, mapping = merge_partmap(split, groups, g.means, g.opacities())
    assert mapping[pieces[0]] != mapping[pieces[2]]
    assert merged.parts[mapping[pieces[0]]].name == "left_half" and merged.parts[mapping[pieces[2]]].name == "right_half"
    assert mapping[pieces[1]] in (mapping[pieces[0]], mapping[pieces[2]])  # the unnamed middle joins one of them
    for grp in groups:
        assert len({split.parts[i].name for i in grp} - {""}) <= 1


# ----------------------------------------------------------------------------- 4. the rebuilt part map
def _check_partmap(pm: PartMap, src: PartMap, view_cap: int | None = None):
    P = pm.n_parts
    assert [p.id for p in pm.parts] == list(range(P))
    z = pm.gaussian_part
    assert np.array_equal(z >= 0, src.gaussian_part >= 0) and z.max() == P - 1
    assert [p.n_gaussians for p in pm.parts] == np.bincount(z[z >= 0], minlength=P).tolist()
    assert sum(p.n_gaussians for p in pm.parts) == sum(p.n_gaussians for p in src.parts) == int((z >= 0).sum())
    assert pm.descriptors.shape == (P, src.descriptors.shape[1])
    assert np.allclose(np.linalg.norm(pm.descriptors, axis=1), 1.0, atol=1e-5)
    assert len(pm.view_descriptors) == len(pm.view_weights) == P
    if view_cap is None:
        assert sum(len(v) for v in pm.view_descriptors) == sum(len(v) for v in src.view_descriptors)
    else:
        assert max(len(v) for v in pm.view_descriptors) <= max(view_cap, max(len(v) for v in src.view_descriptors))
    assert all(len(v) == len(w) for v, w in zip(pm.view_descriptors, pm.view_weights))
    for M in (pm.adjacency, pm.contact, pm.comembership, pm.coobserved, pm.coseparated):
        assert M.shape == (P, P) and np.array_equal(M, M.T) and not np.diag(M).any()
    assert pm.adjacency.min() >= 0 and pm.adjacency.max() <= 1
    assert np.array_equal(pm.adjacency > 0, pm.contact > 0)
    origin = pm.meta["merged_from"]
    assert sorted(i for grp in origin for i in grp) == list(range(src.n_parts)) and len(origin) == P
    for p in pm.parts:
        assert np.all(np.asarray(p.box_half) > 0) and len(p.color) == 3


def test_merge_partmap_invariants_and_roundtrip(oversplit, tmp_path):
    split, g = oversplit["split"], oversplit["g"]
    groups = merge_groups(split)
    before = copy.deepcopy(split)
    exact, mapping = merge_partmap(split, groups, g.means, g.opacities())
    approx, mapping2 = merge_partmap(split, groups)
    assert np.array_equal(mapping, mapping2) and mapping.shape == (split.n_parts,)
    for pm in (exact, approx):
        _check_partmap(pm, split)
        assert pm.gaussian_features is split.gaussian_features
        assert np.array_equal(pm.gaussian_part, np.where(split.gaussian_part >= 0, mapping[split.gaussian_part], -1))
    assert exact.meta["merge"] == {"parts_before": split.n_parts, "parts_after": exact.n_parts, "exact_geometry": True}
    assert approx.meta["merge"]["exact_geometry"] is False
    # view descriptors: all of the pieces', or the largest footprints up to a cap (what the Lifter keeps per part)
    cap = LiftConfig().max_view_descriptors
    assert MergeConfig().max_view_descriptors == cap
    capped, _ = merge_partmap(split, groups, g.means, g.opacities(), max_view_descriptors=cap)
    _check_partmap(capped, split, view_cap=cap)
    big = max((grp for grp in groups if len(grp) > 1), key=lambda grp: sum(len(split.view_descriptors[i]) for i in grp))
    i = int(mapping[big[0]])
    assert len(exact.view_descriptors[i]) == sum(len(split.view_descriptors[j]) for j in big) > cap
    assert len(capped.view_descriptors[i]) == cap == len(capped.view_weights[i])
    assert capped.view_weights[i].min() >= np.sort(exact.view_weights[i])[-cap]
    assert np.array_equal(capped.descriptors, exact.descriptors)
    # the source map is left alone
    assert np.array_equal(split.gaussian_part, before.gaussian_part) and split.n_parts == before.n_parts
    assert [p.name for p in split.parts] == [p.name for p in before.parts] and "merged_from" not in split.meta
    # without the Gaussian centres the box is the union of the pieces' boxes: it contains the exact one
    for a, e in zip(approx.parts, exact.parts):
        lo_a, hi_a = np.subtract(a.box_center, a.box_half), np.add(a.box_center, a.box_half)
        lo_e, hi_e = np.subtract(e.box_center, e.box_half), np.add(e.box_center, e.box_half)
        assert np.all(lo_a <= lo_e + 1e-9) and np.all(hi_a >= hi_e - 1e-9)
    # parts left alone keep everything; an empty group list is the identity
    same, ident = merge_partmap(split, [], g.means, g.opacities())
    assert list(ident) == list(range(split.n_parts))
    assert [vars(p) for p in same.parts] == [vars(p) for p in split.parts]
    assert np.array_equal(same.contact, split.contact) and np.array_equal(same.adjacency, split.adjacency)
    assert np.array_equal(same.comembership, split.comembership) and np.array_equal(same.coobserved, split.coobserved)
    assert np.array_equal(same.coseparated, split.coseparated)
    # save / load with the new arrays
    exact.save(tmp_path / "merged")
    back = PartMap.load(tmp_path / "merged")
    _check_partmap(back, split)
    assert np.array_equal(back.gaussian_part, exact.gaussian_part) and np.array_equal(back.contact, exact.contact)
    for f in ("comembership", "coobserved", "coseparated"):
        assert np.array_equal(getattr(back, f), getattr(exact, f)) and getattr(back, f).dtype == getattr(exact, f).dtype
    assert back.meta["merged_from"] == exact.meta["merged_from"]
    assert [p.name for p in back.parts] == [p.name for p in exact.parts]
    assert len(back.to_web()["parts"]) == exact.n_parts
    # merging in two steps keeps referring to the lifted ids
    step1, m1 = merge_partmap(split, [grp for grp in groups if len(grp) > 1][:1])
    step2, _ = merge_partmap(step1, [sorted({int(m1[i]) for i in grp}) for grp in groups])
    assert step1.n_parts == split.n_parts - 2 and step2.n_parts == exact.n_parts
    assert sorted(map(sorted, step2.meta["merged_from"])) == sorted(map(sorted, exact.meta["merged_from"]))


def test_contact_graph_is_the_lifters(tiny_data, oversplit):
    """Recomputed from the splat with the radius stored at lift time, the contact graph is the lifted one."""
    pm, g = tiny_data["partmap"], oversplit["g"]
    lift = pm.meta["lifting"]
    C = contact_counts(g.means, g.opacities(), pm.gaussian_part, pm.n_parts, lift["adjacency_radius"], lift["min_contact"])
    assert np.array_equal(C, pm.contact)
    p = pm.parts[0]
    idx = np.nonzero(pm.gaussian_part == 0)[0]
    geo = part_geometry(g.means[idx], g.opacities()[idx])
    assert geo["box_center"] == p.box_center and geo["obb_half"] == p.obb_half and geo["centroid"] == p.centroid
    # an old part map has no radius in its meta: the default (3 spacings) gives the same graph here
    old = copy.deepcopy(pm)
    del old.meta["lifting"]["adjacency_radius"], old.meta["lifting"]["min_contact"]
    again, _ = merge_partmap(old, [], g.means, g.opacities())
    del old.meta["lifting"]
    blind, _ = merge_partmap(old, [], g.means, g.opacities())
    old.parts[1].name = old.parts[1].concept = old.parts[1].label = ""
    merged, mapping = merge_partmap(old, [[0, 1]], g.means, g.opacities())
    keep = np.arange(2, pm.n_parts)
    assert np.array_equal(merged.contact[np.ix_(mapping[keep], mapping[keep])], pm.contact[np.ix_(keep, keep)])
    assert np.array_equal(again.contact, pm.contact) and np.array_equal(blind.contact, pm.contact)


def test_old_part_maps_still_load(tiny_data, tmp_path):
    pm: PartMap = copy.deepcopy(tiny_data["partmap"])
    pm.comembership = pm.coobserved = pm.coseparated = None
    pm.save(tmp_path / "old")
    assert not {"comembership", "coobserved", "coseparated"} & set(np.load(tmp_path / "old" / "partmap.npz").files)
    back = PartMap.load(tmp_path / "old")
    assert back.comembership is None and back.coobserved is None and back.coseparated is None
    assert back.n_parts == pm.n_parts and np.array_equal(back.gaussian_part, pm.gaussian_part)
    with pytest.raises(ValueError, match="no co-membership evidence"):
        merge_groups(back)
    back.parts[1].name = back.parts[1].concept = back.parts[1].label = ""
    merged, _ = merge_partmap(back, [[0, 1]])  # explicit groups need no evidence
    assert merged.n_parts == pm.n_parts - 1 and merged.comembership is None
    merged.save(tmp_path / "old_merged")
    assert PartMap.load(tmp_path / "old_merged").n_parts == pm.n_parts - 1


# ----------------------------------------------------------------------------- 5. matcher and guidance
def test_matcher_and_placement_run_on_a_merged_map(oversplit, tmp_path):
    split, g, ref_dir = oversplit["split"], oversplit["g"], oversplit["ref"]
    merged, mapping = merge_partmap(split, merge_groups(split), g.means, g.opacities())
    ref = reference_regions(merged, g.means)
    assert len(ref) == merged.n_parts and np.array_equal(ref.ids, np.arange(merged.n_parts))
    assert ref.adjacency.shape == (merged.n_parts, merged.n_parts) and len(ref.view_descriptors) == merged.n_parts
    lo, hi = g.bounds()
    centre = 0.5 * (lo + hi)
    cam = Camera.look_at(centre + np.array([0.9, 0.5, 1.4]) * np.linalg.norm(hi - lo), centre, width=640, height=480)
    uv, _ = cam.project(ref.centroids)
    rng = np.random.default_rng(0)
    desc = ref.descriptors + rng.normal(0, 0.01, ref.descriptors.shape)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)
    live = RegionSet(ids=np.arange(len(uv)) + 1, descriptors=desc.astype(np.float32), centroids=uv,
                     sizes=np.full(len(uv), 12.0), adjacency=ref.adjacency.copy(), space="2d", pixels=[u[None] for u in uv])
    res = match(ref, live, MatchConfig())
    assert len(res.assigned) == merged.n_parts
    assert np.mean(res.assigned == np.arange(merged.n_parts)) > 0.6
    pkg = author_guidance(ref_dir, split, out=tmp_path / "guidance_split.json")
    moved = remap_guidance(pkg, mapping, merged, split)
    placements = place_anchors(moved["anchors"], ref, live, res, cam)
    assert len(placements) == len(moved["anchors"])


def test_remapped_anchors_stay_where_they_were(oversplit, tmp_path):
    split, g, ref_dir = oversplit["split"], oversplit["g"], oversplit["ref"]
    pkg = author_guidance(ref_dir, split, out=tmp_path / "guidance_split.json")
    merged, mapping = merge_partmap(split, merge_groups(split), g.means, g.opacities())
    assert pkg["partmap"] == partmap_stamp(split)  # author_guidance stamps the package for the map it was authored on
    with pytest.raises(ValueError, match="pass that map"):
        remap_guidance(pkg, mapping, merged)  # ... so the remap wants to see that map
    moved = remap_guidance(pkg, mapping, merged, split)
    assert [a["id"] for a in moved["anchors"]] == [a["id"] for a in pkg["anchors"]] and moved["steps"] == pkg["steps"]
    changed = 0
    for a, b in zip(pkg["anchors"], moved["anchors"]):
        assert b["part_id"] == mapping[a["part_id"]] and b["position"] == a["position"]
        want = np.asarray(a["position"])
        assert np.linalg.norm(anchor_position(merged, None, b) - want) < 1e-4  # offset in the merged box
        assert np.linalg.norm(anchor_position(merged, g, b) - want) < 1e-4  # ... and snapped to the merged part
        assert np.linalg.norm(anchor_position(split, g, a) - want) < 1e-4
        nearest = int(np.argmin(np.sum((g.means - want) ** 2, axis=1)))
        assert merged.gaussian_part[nearest] == b["part_id"]
        changed += a["offset"] != b["offset"]
        assert b["part_name"] == (a["part_name"] or merged.parts[b["part_id"]].name)
    assert changed >= 1, "at least one anchor sat on a cut part, whose box grew"
    assert moved["partmap"] == partmap_stamp(merged) != partmap_stamp(split) == pkg["partmap"]
    # a package without a stamp (as the authoring tools write it) is taken on trust, with the same result
    plain = {k: v for k, v in pkg.items() if k != "partmap"}
    assert remap_guidance(plain, mapping, merged) == moved
    assert remap_guidance(plain, mapping, merged, split) == moved  # with the authoring map every anchor is checked
    # an anchor without a stored position is rebuilt from its offset in the old box
    bare = copy.deepcopy(plain)
    for a in bare["anchors"]:
        del a["position"]
    with pytest.raises(ValueError, match="no position"):
        remap_guidance(bare, mapping, merged)
    for a, b in zip(pkg["anchors"], remap_guidance(bare, mapping, merged, split)["anchors"]):
        assert np.linalg.norm(anchor_position(merged, None, b) - np.asarray(a["position"])) < 1e-4


def test_a_package_is_not_remapped_twice(oversplit, tmp_path):
    """Both id ranges start at 0, so a second remap would run through and bind anchors to the wrong parts."""
    split, g, ref_dir = copy.deepcopy(oversplit["split"]), oversplit["g"], oversplit["ref"]
    pkg = author_guidance(ref_dir, split, out=tmp_path / "guidance_split.json")
    for p in split.parts:
        p.name = p.concept = p.label = ""
    merged, mapping = merge_partmap(split, [[0, 1]], g.means, g.opacities())  # every later id moves down by one
    assert max(a["part_id"] for a in pkg["anchors"]) >= 3 and merged.n_parts == split.n_parts - 1
    once = remap_guidance(pkg, mapping, merged, split)
    with pytest.raises(ValueError, match="already refers to the merged part map"):
        remap_guidance(once, mapping, merged)
    with pytest.raises(ValueError, match="already refers to the merged part map"):
        remap_guidance(once, mapping, merged, split)
    # the same package without the stamp (as the authoring tools would write it on the merged map): the
    # check against the map it claims to be authored on finds the anchors in the wrong boxes
    bare = {k: v for k, v in once.items() if k != "partmap"}
    with pytest.raises(ValueError, match="not authored on that part map"):
        remap_guidance(bare, mapping, merged, split)
    twice = remap_guidance(bare, mapping, merged)  # taken on trust without it: this is the silent failure
    def owner(a):  # the merged part that holds the Gaussian at the anchor's spot
        return merged.gaussian_part[int(np.argmin(np.sum((g.means - np.asarray(a["position"])) ** 2, axis=1)))]

    assert all(owner(a) == b["part_id"] for a, b in zip(pkg["anchors"], once["anchors"]))
    wrong = [b for a, b in zip(pkg["anchors"], twice["anchors"]) if owner(a) != b["part_id"]]
    assert wrong, "the unchecked second remap is expected to misplace an anchor (else this test checks nothing)"
    # a stamp of some other map, and a mapping that does not fit the maps
    alien = dict(pkg, partmap={"parts": 3, "gaussians": 10, "assignment": "0" * 16})
    with pytest.raises(ValueError, match="pass that map"):
        remap_guidance(alien, mapping, merged)
    with pytest.raises(ValueError, match="neither"):
        remap_guidance(alien, mapping, merged, split)
    with pytest.raises(ValueError, match="mapping covers"):
        remap_guidance(pkg, mapping[:-1], merged, split)
    # merging in two steps: the package stamped for the first merge goes on to the second
    second, mapping2 = merge_partmap(merged, [[0, 1]], g.means, g.opacities())
    twice_ok = remap_guidance(once, mapping2, second, merged)
    assert twice_ok["partmap"] == partmap_stamp(second)
    for a, b in zip(pkg["anchors"], twice_ok["anchors"]):
        assert np.linalg.norm(anchor_position(second, None, b) - np.asarray(a["position"])) < 1e-4
        assert b["part_id"] == mapping2[mapping[a["part_id"]]]


# ----------------------------------------------------------------------------- 6. instance folders
def _copy_instance(src, dst, pm: PartMap | None = None):
    shutil.copytree(src, dst)
    if pm is not None:
        pm.save(dst / "lifted")
    return dst


def test_merge_instance_writes_a_sibling_and_never_replaces_unasked(oversplit, tiny_data, tmp_path):
    inst = _copy_instance(tiny_data["ref"], tmp_path / "ref", oversplit["split"])
    before = (inst / "lifted" / "partmap.json").read_bytes()
    rep = merge_instance(inst)
    out = inst / "lifted_merged"
    assert rep["out"] == out.as_posix() and (out / "partmap.npz").exists() and (out / "merge_report.json").exists()
    assert (inst / "lifted" / "partmap.json").read_bytes() == before
    merged = PartMap.load(out)
    split = oversplit["split"]
    assert rep["parts_before"] == split.n_parts and rep["parts_after"] == merged.n_parts < split.n_parts
    assert rep["group_sizes"][:4] == [3, 3, 3, 3] and rep["merged_groups"] == len(rep["group_sizes"])
    assert rep["unchanged_parts"] + rep["merged_groups"] == merged.n_parts and len(rep["mapping"]) == split.n_parts
    cut_names = {oversplit["pm"].parts[p].name for p in oversplit["cut"]} - {""}
    by = {n["name"]: n for n in rep["named"]}
    assert set(by) == {p.name for p in split.parts if p.name}
    for name in cut_names:
        assert by[name]["pieces"] == 3 and by[name]["absorbed"] == 2
        assert by[name]["gaussians_after"] > by[name]["gaussians_before"] > 0
    assert rep["config"]["min_comembership"] == MergeConfig().min_comembership
    assert rep["in_place"] is False and rep["raw_copy"] is None
    assert max(len(v) for v in merged.view_descriptors) <= LiftConfig().max_view_descriptors
    uncapped = merge_instance(inst, MergeConfig(max_view_descriptors=None), out=tmp_path / "all_views")
    assert uncapped["parts_after"] == merged.n_parts
    assert max(len(v) for v in PartMap.load(tmp_path / "all_views").view_descriptors) > LiftConfig().max_view_descriptors
    # the runtime export takes the merged map as it takes a lifted one ...
    web = export_web(inst, tmp_path / "web", merged)
    assert [p["id"] for p in web["parts"]] == list(range(merged.n_parts))
    assert set(web["points"]) == {str(i) for i in range(merged.n_parts)}
    # ... but the server loads <source>/lifted for the descriptors, which here is still the raw map: other ids
    served = PartMap.load(Path(web["source"]) / "lifted")
    assert partmap_stamp(served) != partmap_stamp(merged) and served.n_parts > len(web["parts"])
    with pytest.raises(FileExistsError):
        merge_instance(inst)
    assert merge_instance(inst, overwrite=True)["parts_after"] == merged.n_parts
    # stricter thresholds from the same lifted map, into another folder
    strict = merge_instance(inst, MergeConfig(min_comembership=1.01), out=tmp_path / "strict")
    assert strict["parts_after"] == strict["parts_before"] and strict["group_sizes"] == []
    # asked to replace lifted/: the raw map is kept next to it, and a second run refuses to merge the merged map
    with pytest.raises(FileExistsError):
        merge_instance(inst, out="lifted")
    rep = merge_instance(inst, out="lifted", overwrite=True)
    assert rep["in_place"] is True and rep["raw_copy"] == (inst / "lifted_raw").as_posix()
    assert (inst / "lifted_raw" / "partmap.json").read_bytes() == before
    assert PartMap.load(inst / "lifted").n_parts == merged.n_parts
    # merged in place, the default export and the map the server loads are one id space
    web = export_web(inst, tmp_path / "web_in_place")
    served = PartMap.load(Path(web["source"]) / "lifted")
    assert partmap_stamp(served) == partmap_stamp(merged) and len(web["parts"]) == served.n_parts
    # and the report's mapping takes a package authored on the raw map there
    raw = PartMap.load(inst / "lifted_raw")
    pkg = author_guidance(inst, raw, out=tmp_path / "guidance_raw.json")
    moved = remap_guidance(pkg, np.array(rep["mapping"]), served, raw)
    assert moved["partmap"] == partmap_stamp(served)
    with pytest.raises(FileExistsError, match="raw"):
        merge_instance(inst, out="lifted", overwrite=True)
    assert merge_instance(inst, lifted="lifted_raw", out="lifted", overwrite=True)["parts_after"] == merged.n_parts


def test_add_evidence_to_a_part_map_lifted_before(tiny_data, tmp_path):
    pm: PartMap = tiny_data["partmap"]
    old = copy.deepcopy(pm)
    old.comembership = old.coobserved = old.coseparated = None
    inst = _copy_instance(tiny_data["ref"], tmp_path / "ref", old)
    with pytest.raises(ValueError, match="no co-membership evidence"):
        merge_instance(inst)
    got = add_evidence(inst, masks="gt", device="cpu")
    back = PartMap.load(inst / "lifted")
    for f in ("comembership", "coobserved", "coseparated"):
        assert np.array_equal(getattr(got, f), getattr(pm, f)) and np.array_equal(getattr(back, f), getattr(pm, f))
    assert np.array_equal(back.gaussian_part, pm.gaussian_part)
    assert [p.name for p in back.parts] == [p.name for p in pm.parts]
    assert np.allclose(back.descriptors, pm.descriptors)
    assert merge_instance(inst)["parts_before"] == pm.n_parts


# ----------------------------------------------------------------------------- 7. parts the lifter cut itself
def test_merging_repairs_what_the_lifter_cut_on_a_procedural_bicycle():
    """Thin, self-occluding parts (rims, spokes) come out of the lifter as several disconnected pieces even with
    perfect masks. The masks say they belong together; no merged part may mix two ground-truth parts."""
    from cwar.gs.raster import Rasterizer
    from cwar.synth.categories import make_object
    from cwar.synth.dataset import capture_views

    obj = make_object("bicycle", seed=0, reference=True, detail=0.4)
    g = obj.to_gaussians(0)
    table = [{"name": p.name, "concept": p.concept} for p in obj.parts]
    lo, hi = g.bounds()
    ras = Rasterizer(g, device="cpu")
    cams = capture_views(lo, hi, 12, np.random.default_rng(0), 128, 96)
    views = [View(c, ras.render_labels(c, g.extra["gt_part"], len(obj.parts), min_alpha=0.5) + 1) for c in cams]
    pm = Lifter(g, LiftConfig(min_part_gaussians=6, min_view_pixels=3), device="cpu").run(views).partmap

    class NoEvidence(Lifter):
        def merge_evidence(self, z, labels, P):
            return None, None, None

    # the lifted map is the same with the evidence step taken out: it is recorded, and nothing depends on it
    bare = NoEvidence(g, LiftConfig(min_part_gaussians=6, min_view_pixels=3), device="cpu").run(views).partmap
    assert bare.comembership is None and pm.comembership.shape == (pm.n_parts, pm.n_parts)
    assert np.array_equal(bare.gaussian_part, pm.gaussian_part) and np.array_equal(bare.contact, pm.contact)
    assert np.array_equal(bare.adjacency, pm.adjacency) and np.array_equal(bare.descriptors, pm.descriptors)
    assert [vars(p) for p in bare.parts] == [vars(p) for p in pm.parts]
    assert {k: v for k, v in pm.meta["lifting"].items()} == bare.meta["lifting"]
    before = match_to_ground_truth(pm, g.extra["gt_part"], table)
    owner = [p.gt["name"] for p in pm.parts]
    assert pm.n_parts > len(table), "this object is meant to come out over-split"
    groups = merge_groups(pm)
    for grp in groups:
        assert len({owner[i] for i in grp}) == 1, [owner[i] for i in grp]
    merged, _ = merge_partmap(pm, groups, g.means, g.opacities())
    for p in merged.parts:
        p.name = p.concept = p.label = ""
    after = match_to_ground_truth(merged, g.extra["gt_part"], table)
    assert merged.n_parts < pm.n_parts
    assert after["ari"] > before["ari"] and after["mean_best_iou"] >= before["mean_best_iou"]
    # touching pieces only: no more merges than with the gap allowed, and still none across ground-truth parts
    strict = merge_groups(pm, MergeConfig(contact_gap=0.0))
    assert len(groups) <= len(strict) <= pm.n_parts
    for grp in strict:
        assert len({owner[i] for i in grp}) == 1
