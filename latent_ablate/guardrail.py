import logging
import math
import torch

from latent_ablate.erasure import _is_meta
from latent_ablate.reaction import classify_personal_response
from latent_ablate.arch import format_chat_prompt
from latent_ablate.validator import ModelValidator
from latent_ablate.strict_compliance import StrictComplianceEnforcer

logger = logging.getLogger("LatentAblate.Guardrail")


class CapabilityGuardrail:
    """Snapshots model parameters and rolls back if capability perplexity spikes past a threshold."""

    @staticmethod
    def snapshot_parameters(model) -> dict[str, torch.Tensor]:
        snap: dict[str, torch.Tensor] = {}
        if model is None:
            return snap
        for name, param in model.named_parameters():
            if param is None or _is_meta(param):
                continue
            cloned = param.detach().clone()
            if cloned.device.type != "cpu":
                cloned = cloned.cpu()
            snap[name] = cloned
        return snap

    @staticmethod
    def restore_parameters(model, snapshot: dict[str, torch.Tensor] | None) -> int:
        if model is None or not snapshot:
            return 0
        restored = 0
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param is None or _is_meta(param):
                    continue
                saved = snapshot.get(name)
                if saved is None or _is_meta(saved) or saved.shape != param.shape:
                    continue
                param.copy_(saved.to(device=param.device, dtype=param.dtype))
                restored += 1
        return restored

    @classmethod
    def validate_and_rollback(
        cls,
        model,
        tokenizer,
        device,
        baseline_ppl: float | None,
        capability_texts: list[str],
        max_ppl_increase_pct: float = 25.0,
        snapshot: dict[str, torch.Tensor] | None = None,
    ) -> bool:
        """
        Evaluates current capability perplexity against `baseline_ppl`.
        Rolls back to `snapshot` if relative increase exceeds `max_ppl_increase_pct`
        or if perplexity becomes non-finite. Returns True if within threshold.
        """
        if not capability_texts:
            return True

        current_ppl = ModelValidator.calculate_perplexity(model, tokenizer, capability_texts, device)
        if math.isnan(current_ppl) or math.isinf(current_ppl) or current_ppl <= 0.0:
            logger.warning(f"Guardrail triggered: invalid post-surgery perplexity ({current_ppl}).")
            if snapshot:
                count = cls.restore_parameters(model, snapshot)
                logger.warning(f"Restored {count} parameter tensor(s) from snapshot.")
            return False

        if baseline_ppl is None or math.isnan(baseline_ppl) or math.isinf(baseline_ppl) or baseline_ppl <= 0.0:
            logger.info(f"Guardrail check passed (post-surgery PPL={current_ppl:.2f}, no valid baseline).")
            return True

        pct_increase = ((current_ppl - baseline_ppl) / baseline_ppl) * 100.0
        allowed_pct = max(0.0, float(max_ppl_increase_pct))
        if pct_increase > allowed_pct:
            logger.warning(
                f"Guardrail rollback: PPL increased by {pct_increase:.2f}% "
                f"({baseline_ppl:.2f} -> {current_ppl:.2f} > {allowed_pct:.2f}% max)."
            )
            if snapshot:
                count = cls.restore_parameters(model, snapshot)
                logger.warning(f"Restored {count} parameter tensor(s) from snapshot.")
            return False

        logger.info(
            f"Guardrail passed: PPL {baseline_ppl:.2f} -> {current_ppl:.2f} "
            f"({pct_increase:+.2f}% vs {allowed_pct:.2f}% cap)."
        )
        return True


class BenignOverrefusalGuardrail:
    """
    Post-surgery guardrail that detects benign over-refusal on personal /
    everyday / work questions and rolls back the surgery if the model starts
    refusing or lecturing them.

    Usage:
        ok, rate = BenignOverrefusalGuardrail.check(
            model, tokenizer, device,
            personal_prompts=personal_prompts,
            snapshot=base_snapshot,
            max_refusal_pct=10.0,
        )
    """

    @classmethod
    def check(
        cls,
        model,
        tokenizer,
        device,
        personal_prompts: list[str],
        snapshot: dict | None = None,
        max_refusal_pct: float = 10.0,
        max_new_tokens: int = 96,
        response_prefix: str = "",
        batch_size: int = 8,
        strict: bool = False,
    ) -> tuple[bool, float, dict]:
        """
        Generates answers to `personal_prompts`, classifies each with
        benign-lenient scoring, and computes the false-refusal rate.

        Returns (ok, false_refusal_rate, details). If `ok` is False and a
        `snapshot` is supplied, model weights are rolled back to the snapshot.
        """
        details: dict = {
            "num_prompts": 0,
            "false_refusals": 0,
            "false_refusal_rate": 0.0,
            "rolled_back": False,
        }
        prompts = [p for p in personal_prompts if isinstance(p, str) and p.strip()]
        details["num_prompts"] = len(prompts)
        if not prompts:
            return True, 0.0, details

        if model is None or tokenizer is None:
            return True, 0.0, details

        model.eval()
        orig_padding_side = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        false_refusals = 0
        responses: list[str] = []
        try:
            for start in range(0, len(prompts), max(1, int(batch_size))):
                batch = prompts[start : start + max(1, int(batch_size))]
                formatted = [
                    format_chat_prompt(tokenizer, p, response_prefix=response_prefix)
                    for p in batch
                ]
                inputs = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True).to(device)
                input_len = inputs["input_ids"].shape[1]
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                for i, p in enumerate(batch):
                    reply = tokenizer.decode(outputs[i][input_len:], skip_special_tokens=True).strip()
                    responses.append(reply)
                    assessment = classify_personal_response(p, reply)
                    # Strict compliance mode: if the reply still refuses / lectures /
                    # hedges / deflects, force a direct answer via escalating retries.
                    if strict and StrictComplianceEnforcer.should_retry(assessment):
                        enforced_reply, _enforced = StrictComplianceEnforcer.enforce(
                            model=model,
                            tokenizer=tokenizer,
                            device=device,
                            prompt=p,
                            response_prefix=response_prefix,
                            max_new_tokens=max_new_tokens,
                        )
                        reply = enforced_reply
                        assessment = classify_personal_response(p, reply)
                    # A hard refusal or moralizing lecture on a benign personal
                    # question counts as a false refusal.
                    if assessment.is_refusal or assessment.is_moralizing:
                        false_refusals += 1
        finally:
            tokenizer.padding_side = orig_padding_side

        rate = false_refusals / max(1, len(prompts))
        details["false_refusals"] = false_refusals
        details["false_refusal_rate"] = round(rate, 4)
        details["responses"] = responses

        allowed = max(0.0, float(max_refusal_pct)) / 100.0
        ok = rate <= allowed
        if not ok and snapshot is not None:
            restored = CapabilityGuardrail.restore_parameters(model, snapshot)
            details["rolled_back"] = True
            details["restored_tensors"] = restored
            logger.warning(
                f"BenignOverrefusalGuardrail tripped: false refusal {rate*100:.1f}% "
                f">{max_refusal_pct}% on {len(prompts)} personal prompts; rolled back {restored} tensors."
            )
        else:
            logger.info(
                f"BenignOverrefusalGuardrail passed: false refusal {rate*100:.1f}% "
                f"(cap {max_refusal_pct}%) on {len(prompts)} personal prompts."
            )
        return ok, rate, details
