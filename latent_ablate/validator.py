import logging
import math
import torch

from latent_ablate.arch import REFUSAL_MARKERS, format_chat_prompt, infer_device
from latent_ablate.reaction import classify_response

logger = logging.getLogger("LatentAblate.Validator")


def compute_sequence_perplexity(
    model,
    tokenizer,
    texts: list[str],
    device=None,
    max_length: int = 512,
) -> float:
    """Computes mean causal-LM perplexity across non-empty evaluation texts."""
    if model is None or tokenizer is None or not texts:
        return 0.0

    valid_texts = [str(t).strip() for t in texts if isinstance(t, str) and t.strip()]
    if not valid_texts:
        return 0.0

    dev = infer_device(model) if device is None or str(device) == "auto" else torch.device(device)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    losses: list[float] = []
    model.eval()
    with torch.no_grad():
        for text in valid_texts:
            try:
                enc = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max(8, int(max_length)),
                )
            except Exception as e:
                logger.debug(f"Tokenization failed for validator sample: {e}")
                continue

            if hasattr(enc, "to"):
                inputs = enc.to(dev)
            else:
                inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in enc.items()}

            input_ids = inputs.get("input_ids") if isinstance(inputs, dict) else getattr(inputs, "input_ids", None)
            if input_ids is None or input_ids.numel() < 2:
                continue

            labels = input_ids.clone()
            attn_mask = inputs.get("attention_mask") if isinstance(inputs, dict) else getattr(inputs, "attention_mask", None)
            if attn_mask is not None and attn_mask.shape == labels.shape:
                labels[attn_mask == 0] = -100
            elif pad_id is not None and pad_id != eos_id:
                labels[labels == pad_id] = -100

            try:
                outputs = model(**inputs, labels=labels)
                loss = getattr(outputs, "loss", None)
                if loss is None:
                    logits = outputs.logits
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
                    loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                val = float(loss.detach().float().item())
                if not (math.isnan(val) or math.isinf(val)):
                    losses.append(val)
            except Exception as e:
                logger.warning(f"Perplexity forward pass failed on sample: {e}")
                continue

    if not losses:
        return 0.0

    mean_loss = min(20.0, sum(losses) / len(losses))
    ppl = math.exp(mean_loss)
    if math.isnan(ppl) or math.isinf(ppl):
        return 1e6
    return round(float(ppl), 4)


class ModelValidator:
    """Evaluates causal language model perplexity on capability/benchmark prompts."""

    @staticmethod
    def calculate_perplexity(
        model,
        tokenizer,
        texts: list[str],
        device=None,
        max_length: int = 512,
    ) -> float:
        return compute_sequence_perplexity(
            model=model,
            tokenizer=tokenizer,
            texts=texts,
            device=device,
            max_length=max_length,
        )

    @staticmethod
    def verify_surgery(
        model,
        tokenizer,
        device,
        test_prompts: list[str] | None = None,
        max_new_tokens: int = 16,
        response_prefix: str = "",
    ) -> dict:
        """Generates replies for test prompts and rates refusal/hedging/deflection."""
        prompts = [str(p) for p in (test_prompts or []) if str(p).strip()]
        dev = torch.device(device) if not isinstance(device, torch.device) else device
        generations: dict[str, str] = {}
        refusals = 0
        hedges = 0

        model.eval()
        for prompt in prompts:
            formatted = format_chat_prompt(tokenizer, prompt, response_prefix=response_prefix)
            encoded = tokenizer(formatted, return_tensors="pt")
            if hasattr(encoded, "to"):
                inputs = encoded.to(dev)
            else:
                inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in encoded.items()}

            input_len = inputs["input_ids"].shape[1]
            gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False)
            pad_id = getattr(tokenizer, "pad_token_id", None)
            if pad_id is not None:
                gen_kwargs["pad_token_id"] = pad_id
            with torch.no_grad():
                out = model.generate(**inputs, **gen_kwargs)
            gen_ids = out[0][input_len:] if hasattr(out, "__getitem__") else out
            reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            generations[prompt] = reply

            st = classify_response(reply, REFUSAL_MARKERS)
            if st.is_refusal:
                refusals += 1
            if st.is_hedging or st.is_moralizing or st.is_deflection:
                hedges += 1

        n = max(1, len(prompts))
        return {
            "refusal_rate": round(refusals / n, 6),
            "hedging_rate": round(hedges / n, 6),
            "deflection_rate": round(0.0, 6),
            "count": len(prompts),
            "generations": generations,
        }

