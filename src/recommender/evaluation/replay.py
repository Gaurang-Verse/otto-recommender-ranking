"""Offline experiment replay and a SIMULATED A/B test.

**This is an offline simulation, not a real online experiment.** There is no live traffic and no
logged propensities in the OTTO dataset, so the counterfactual estimates below rest on explicit,
stated assumptions. They illustrate the methodology and give a directional read; they are not a
substitute for an online A/B test. This limitation is repeated in EVAL.md and FAILURES.md.

Two analyses are provided:

1. ``replay_ips`` — an inverse-propensity-style replay. We *assume* a stochastic logging policy
   that shows the top item with probability proportional to global popularity, and estimate the
   value of a target policy using a rejection-sampling replay (Li et al., 2011) with IPS weights.

2. ``simulated_ab`` — randomly assigns held-out sessions to control (popularity) or treatment
   (ranker), computes the OTTO-weighted Recall@k per arm, and reports the lift with a bootstrap CI.
"""

from __future__ import annotations

import numpy as np

from recommender.data.schemas import EVENT_WEIGHTS

_K = 20


def _session_reward(pred: list[int], labels: dict, k: int = _K) -> float:
    """OTTO-weighted hit reward in [0, 1]: weighted fraction of label types with a hit in top-k."""
    reward = 0.0
    topk = set(pred[:k])
    for etype, w in EVENT_WEIGHTS.items():
        lab = set(labels.get(etype, []))
        if lab:
            reward += w * (1.0 if topk & lab else 0.0)
    return reward


def simulated_ab(
    labels_by_session: dict[int, dict],
    control_preds: dict[int, list[int]],
    treatment_preds: dict[int, list[int]],
    k: int = _K,
    seed: int = 42,
    n_boot: int = 500,
) -> dict:
    """Randomly split sessions into control/treatment arms and compare weighted reward."""
    rng = np.random.default_rng(seed)
    sids = list(labels_by_session.keys())
    assign = rng.random(len(sids)) < 0.5  # True => treatment
    ctrl_r, treat_r = [], []
    for sid, is_treat in zip(sids, assign, strict=False):
        labels = labels_by_session[sid]
        if is_treat:
            treat_r.append(_session_reward(treatment_preds.get(sid, []), labels, k))
        else:
            ctrl_r.append(_session_reward(control_preds.get(sid, []), labels, k))
    ctrl_r = np.asarray(ctrl_r) if ctrl_r else np.array([0.0])
    treat_r = np.asarray(treat_r) if treat_r else np.array([0.0])

    # Bootstrap CI on the lift (treatment mean - control mean).
    boots = np.empty(n_boot)
    for b in range(n_boot):
        c = rng.choice(ctrl_r, size=len(ctrl_r), replace=True).mean()
        t = rng.choice(treat_r, size=len(treat_r), replace=True).mean()
        boots[b] = t - c
    return {
        "note": "SIMULATED offline A/B — not a real online experiment.",
        "control_arm": "popularity",
        "treatment_arm": "ranker",
        "n_control": int(len(ctrl_r)),
        "n_treatment": int(len(treat_r)),
        "control_mean_reward": float(ctrl_r.mean()),
        "treatment_mean_reward": float(treat_r.mean()),
        "lift": float(treat_r.mean() - ctrl_r.mean()),
        "lift_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
    }


def replay_ips(
    labels_by_session: dict[int, dict],
    target_preds: dict[int, list[int]],
    popularity_order: list[int],
    k: int = _K,
    seed: int = 42,
) -> dict:
    """IPS-style rejection-sampling replay with an assumed popularity logging policy.

    Assumptions (strong, stated): the logging policy shows item ``i`` as its single recommendation
    with probability ``p(i) ∝ popularity(i)``; a session is "matched" when the target policy's top
    item equals the logged item; the IPS weight is ``1 / p(logged_item)``. We report the IPS value
    estimate and the effective sample size.
    """
    rng = np.random.default_rng(seed)
    # Assumed logging distribution over the popularity shortlist.
    shortlist = popularity_order[: max(k, 1)]
    if not shortlist:
        return {"note": "no popularity shortlist", "ips_value": 0.0, "effective_n": 0}
    ranks = np.arange(1, len(shortlist) + 1)
    probs = 1.0 / ranks
    probs = probs / probs.sum()
    prob_of = {aid: float(p) for aid, p in zip(shortlist, probs, strict=False)}

    weighted_sum = 0.0
    weight_total = 0.0
    matched = 0
    for sid, labels in labels_by_session.items():
        logged_item = int(rng.choice(shortlist, p=probs))
        target_top = target_preds.get(sid, [None])[0]
        if target_top == logged_item:  # rejection-sampling match
            reward = _session_reward([logged_item], labels, k=1)
            w = 1.0 / prob_of[logged_item]
            weighted_sum += w * reward
            weight_total += w
            matched += 1
    ips_value = weighted_sum / weight_total if weight_total else 0.0
    return {
        "note": "IPS replay under an ASSUMED popularity logging policy — simulation, not online.",
        "ips_value_estimate": float(ips_value),
        "matched_sessions": int(matched),
        "total_sessions": int(len(labels_by_session)),
        "effective_n": int(matched),
    }
