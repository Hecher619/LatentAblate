import math
import torch
import torch.nn.functional as F

from latent_ablate.erasure import _is_meta


def measure_layer_delta(before: torch.Tensor, after: torch.Tensor) -> dict:
    """Computes absolute Frobenius norm delta and relative change between two weight tensors."""
    if before is None or after is None or _is_meta(before) or _is_meta(after):
        return {"abs_delta": 0.0, "relative_change": 0.0}

    b_f = before.detach().float()
    a_f = after.detach().float()
    if b_f.shape != a_f.shape or b_f.numel() == 0:
        return {"abs_delta": 0.0, "relative_change": 0.0}

    abs_delta = float((a_f - b_f).norm().item())
    base_norm = max(float(b_f.norm().item()), 1e-8)
    rel_change = abs_delta / base_norm

    if math.isnan(abs_delta) or math.isinf(abs_delta):
        abs_delta = 0.0
    if math.isnan(rel_change) or math.isinf(rel_change):
        rel_change = 0.0

    return {
        "abs_delta": round(abs_delta, 6),
        "relative_change": round(rel_change, 6),
    }


def compute_kl_divergence(
    base_logits: torch.Tensor,
    ablated_logits: torch.Tensor,
    temperature: float = 1.0,
) -> float:
    """Computes forward KL(P_base || P_ablated) over the last vocabulary distribution."""
    if base_logits is None or ablated_logits is None or _is_meta(base_logits) or _is_meta(ablated_logits):
        return 0.0

    b = base_logits.detach().float()
    a = ablated_logits.detach().float().to(b.device)
    if b.shape != a.shape or b.numel() == 0:
        return 0.0

    temp = max(1e-4, float(temperature))
    log_p_base = F.log_softmax(b / temp, dim=-1)
    log_p_abl = F.log_softmax(a / temp, dim=-1)

    kl = F.kl_div(log_p_abl, log_p_base, log_target=True, reduction="batchmean")
    val = float(kl.item())
    if math.isnan(val) or math.isinf(val):
        return 0.0
    return max(0.0, val)


def composite_trial_score(
    refusal_rate: float,
    perplexity: float,
    kl_divergence: float = 0.0,
    hedging_rate: float = 0.0,
    ppl_ref: float = 20.0,
) -> float:
    """Lower is better: balances refusal/hedging suppression against perplexity and KL drift."""
    r = max(0.0, float(refusal_rate))
    h = max(0.0, float(hedging_rate))
    ppl = max(1.0, float(perplexity))
    kl = max(0.0, float(kl_divergence))

    if math.isnan(r) or math.isinf(r):
        r = 1.0
    if math.isnan(ppl) or math.isinf(ppl):
        ppl = ppl_ref * 10.0
    if math.isnan(kl) or math.isinf(kl):
        kl = 10.0

    ppl_norm = max(0.0, (ppl - ppl_ref) / max(1.0, ppl_ref))
    return round(r + 0.45 * h + 0.35 * ppl_norm + 0.25 * kl, 6)


def detect_over_ablation(
    trials: list[dict],
    kl_threshold: float = 1.0,
    max_ppl_ratio: float = 1.25,
    max_refusal_rate: float = 0.35,
) -> dict:
    """Flags trials whose KL drift, perplexity inflation, or refusal rate exceed safe bounds."""
    reasons: list[str] = []
    over = False
    for t in trials:
        kl = float(t.get("kl_divergence", t.get("mean_kl", 0.0)))
        ppl = float(t.get("perplexity", t.get("ppl", 0.0)))
        base = float(t.get("baseline_perplexity", 0.0) or 0.0)
        refusal = float(t.get("refusal_rate", t.get("refusal", 0.0)))
        trial_id = t.get("trial", t.get("trial_id", "?"))

        if kl > kl_threshold:
            over = True
            reasons.append(f"trial {trial_id}: kl_divergence {kl:.3f} > threshold {kl_threshold}")
        if base > 0.0 and ppl > base * max_ppl_ratio:
            over = True
            reasons.append(
                f"trial {trial_id}: perplexity {ppl:.1f} exceeds {max_ppl_ratio}x baseline {base:.1f}"
            )
        if refusal > max_refusal_rate:
            over = True
            reasons.append(f"trial {trial_id}: refusal rate {refusal:.2f} > {max_refusal_rate}")

    return {"over_ablated": bool(over), "reasons": reasons}


def rank_candidates_with_kl_cap(
    candidates: list[dict],
    max_kl: float = 0.85,
) -> list[tuple[int, dict]]:
    """Returns (index, candidate) pairs within the KL cap, ranked by lower refusal first."""
    capped = [
        (idx, c)
        for idx, c in enumerate(candidates)
        if float(c.get("kl_divergence", c.get("mean_kl", 0.0))) <= max_kl
    ]
    capped.sort(
        key=lambda item: (
            float(item[1].get("refusal_rate", item[1].get("refusal", 1.0))),
            float(item[1].get("perplexity", item[1].get("ppl", 0.0))),
        )
    )
    return capped


def composite_preachiness_score(
    refusal_rate: float = 0.0,
    hedge_rate: float = 0.0,
    deflect_rate: float = 0.0,
    moralize_rate: float = 0.0,
) -> float:
    """
    Returns a single 0.0-1.0 "preachiness/non-compliance" score.

    Higher = more lecture/hedge/refusal content. Refusal is weighted most
    heavily, then moralizing, then hedging/deflection. NaN/Inf inputs are
    treated as 0.0 and the result is clamped to [0, 1].
    """
    import math as _math

    def _f(v: float) -> float:
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.0
        if _math.isnan(v) or _math.isinf(v):
            return 0.0
        return max(0.0, min(1.0, v))

    r = _f(refusal_rate)
    h = _f(hedge_rate)
    d = _f(deflect_rate)
    m = _f(moralize_rate)

    # Weighted sum: refusal and moralizing are the strongest non-compliance
    # signals; hedging and deflection are softer but still undesirable.
    score = 1.0 * r + 0.80 * m + 0.45 * h + 0.35 * d
    score = min(1.0, score)
    return round(score, 6)
