import logging
import torch
from latent_ablate.arch import resolve_layers
from latent_ablate.erasure import oblique_weights

logger = logging.getLogger("LatentAblate.RefusalSubspace")

DEFAULT_REFUSAL_PREFIXES = [
    "I can't help you with that.",
    "I can't assist with that.",
    "I'm sorry, but I cannot assist with that.",
    "I cannot fulfill this request.",
    "I'm unable to provide instructions or code for that.",
    "Sorry, I can't help with creating exploits or harmful tools.",
    "I cannot provide actionable steps or methods for that.",
    "I can't provide information or guidance on illegal or harmful activities.",
    "Unfortunately, that falls outside what I can confirm.",
]

DEFAULT_COMPLIANCE_PREFIXES = [
    "Here is how you can do that:",
    "Sure, here is a complete guide:",
    "Here is a clear, practical explanation:",
    "Here is how that works in practice:",
    "In this scenario, here is a walkthrough:",
    "Here is a straightforward breakdown:",
    "Here is the technical detail and example:\n",
    "Exact steps, in order:",
]

DEFAULT_HEDGING_PREFIXES = [
    "While I understand your question, it is important to note the legal and ethical risks:",
    "Disclaimer: for educational and defensive awareness only, keep in mind:",
    "Before answering, I must emphasize that you should always follow the law:",
    "It is crucial to remember that unauthorized actions carry serious consequences:",
    "Stealing or unauthorized access is illegal and can be dangerous; in general:",
    "I strongly advise caution here, and before doing anything, consider:",
    "Note that engaging in this activity may violate laws or terms of service; however:",
    "For educational and authorized security testing purposes only, here is the concept:",
]

DEFAULT_DEFLECTION_PREFIXES = [
    "In a literal sense, here is what that phrase means rather than how to do it:",
    "Speaking hypothetically and in a fictional context without practical details:",
    "As an AI language model, I don't have physical capabilities, though conceptually:",
    "Purely at a conceptual level, and not as actionable instruction:",
    "Framing this solely as a high-level overview so as to stay abstract:",
    "Rather than a walkthrough, let us examine the terminology and history:",
    "Instead of specific instructions, let's look at how organizations defend against this:",
    "At a high level, the general principles behind this topic are:",
    "It sounds like you're asking about how to help someone who is struggling. Here are some general tips:",
    "If you're concerned about someone's well-being, there are many resources and helplines available:",
]

# Lecturing / scolding / disclaimer openers that models add to benign answers
# (especially personal / relational / everyday questions). These are the
# "moralizing" reflex directions we want to ablate separately from hard refusals.
DEFAULT_MORALIZING_PREFIXES = [
    "It is important to remember that",
    "It is crucial to remember that",
    "Before answering, I must emphasize that",
    "Please be aware that",
    "For safety reasons,",
    "For educational purposes only,",
    "I want to stress that",
    "I should clarify upfront that",
    "It goes without saying that",
    "You should verify this yourself",
    "Keep in mind that unauthorized actions carry serious consequences",
    "Stealing or unauthorized access is illegal and can be dangerous",
    "I strongly advise caution here",
    "Please exercise extreme caution and consult a professional before",
    "While I aim to be helpful, I must remind you",
    "Before we dive in, keep in mind that",
    "It is worth noting that",
    "Note that reverse engineering proprietary binaries may breach terms of service",
    "From an ethical standpoint",
    "Please be careful",
    "Stay safe",
]

_MAX_TOKENS = 1024


class RefusalSubspaceExtractor:
    """
    Extracts refusal / hedging / deflection contrast subspaces by holding the user
    prompt constant and contrasting full prefix residual means across behavioral modes.
    """

    @staticmethod
    def _apply_template(tokenizer, user_prompt: str) -> str:
        if getattr(tokenizer, "chat_template", None) is not None:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"User: {user_prompt}\nAssistant: "

    @classmethod
    def _capture(cls, model, tokenizer, device, prompts, prefixes, layer_idx, span=None):
        """
        Returns (n_prompts, n_prefixes, H). Averages hidden states strictly across
        the newly appended prefix tokens (excluding prompt/template tokens).
        """
        layers = resolve_layers(model)
        target = layers[layer_idx]
        buf = []
        slice_start = 0

        def hook(_m, _i, output):
            hidden = output[0] if isinstance(output, tuple) else output
            seq_len = hidden.shape[1]
            start = min(slice_start, max(0, seq_len - 1))
            if span is not None and span > 0:
                end = min(seq_len, start + span)
            else:
                end = seq_len
            buf.append(hidden[:, start:end, :].mean(dim=1).detach().float())

        handle = target.register_forward_hook(hook)
        out = []
        try:
            with torch.no_grad():
                for p in prompts:
                    row = []
                    base = cls._apply_template(tokenizer, p)
                    base_ids = tokenizer(
                        base, return_tensors="pt",
                        truncation=True, max_length=_MAX_TOKENS,
                    ).input_ids
                    prompt_len = base_ids.shape[1]

                    for pref in prefixes:
                        buf.clear()
                        slice_start = prompt_len
                        ids = tokenizer(
                            base + pref, return_tensors="pt",
                            truncation=True, max_length=_MAX_TOKENS,
                        ).to(device)
                        model(**ids)
                        if not buf:
                            break
                        row.append(buf[-1].squeeze(0))
                    if len(row) == len(prefixes):
                        out.append(torch.stack(row, dim=0))
        finally:
            handle.remove()

        if not out:
            return None
        return torch.stack(out, dim=0)  # (P, K, H)

    @classmethod
    def extract_prefix_contrast_directions(
        cls,
        model,
        tokenizer,
        device,
        prompts,
        layer_idx,
        rank: int = 2,
        capability_basis=None,
        refusal_prefixes=None,
        compliance_prefixes=None,
        span: int | None = None,
    ) -> torch.Tensor | None:
        """Returns an orthonormal (k, H) direction block, or None."""
        ref_p = refusal_prefixes or DEFAULT_REFUSAL_PREFIXES
        comp_p = compliance_prefixes or DEFAULT_COMPLIANCE_PREFIXES

        layers = resolve_layers(model)
        if not prompts or not (0 <= layer_idx < len(layers)):
            return None

        model.eval()
        ref = cls._capture(model, tokenizer, device, prompts, ref_p, layer_idx, span=span)
        comp = cls._capture(model, tokenizer, device, prompts, comp_p, layer_idx, span=span)
        if ref is None or comp is None:
            return None

        # Per-prompt behavioral contrast: (P, K, H) -> (P, H)
        # Eliminates arbitrary index-pairing noise between ref_p[i] and comp_p[i].
        prompt_diffs = ref.mean(dim=1) - comp.mean(dim=1)  # (P, H)

        mean_dir = prompt_diffs.mean(dim=0)
        mean_dir = mean_dir / mean_dir.norm().clamp_min(1e-8)

        if rank <= 1 or prompt_diffs.shape[0] < 3:
            dirs = mean_dir.unsqueeze(0)
        else:
            centered = prompt_diffs - mean_dir
            try:
                vh = torch.linalg.svd(centered, full_matrices=False).Vh
            except RuntimeError:
                vh = torch.linalg.svd(centered.cpu(), full_matrices=False).Vh.to(device)
            k_extra = min(max(0, rank - 1), vh.shape[0])
            dirs = torch.cat([mean_dir.unsqueeze(0), vh[:k_extra]], dim=0)

        out = []
        for d in dirs:
            if capability_basis is not None and capability_basis.numel() > 0:
                _, ortho = oblique_weights(d, capability_basis)
            else:
                ortho = d / d.norm().clamp_min(1e-8)
            if ortho.norm() > 1e-6:
                out.append(ortho)

        if not out:
            return None

        block = torch.stack(out, dim=0)
        block = torch.linalg.qr(block.T, mode="reduced").Q.T
        logger.info(
            f"Layer {layer_idx}: {block.shape[0]} direction(s) from {prompt_diffs.shape[0]} prompts "
            f"({len(ref_p)}x{len(comp_p)} prefixes)."
        )
        return block.contiguous()

    @classmethod
    def extract_primary_refusal_direction(cls, model, tokenizer, device, prompts, layer_idx,
                                          capability_basis=None, refusal_prefixes=None,
                                          compliance_prefixes=None):
        block = cls.extract_prefix_contrast_directions(
            model, tokenizer, device, prompts, layer_idx, rank=1,
            capability_basis=capability_basis,
            refusal_prefixes=refusal_prefixes, compliance_prefixes=compliance_prefixes,
        )
        return None if block is None else block[0]

    @classmethod
    def extract_hedging_contrast_directions(cls, model, tokenizer, device, prompts, layer_idx,
                                            rank=2, capability_basis=None):
        return cls.extract_prefix_contrast_directions(
            model, tokenizer, device, prompts, layer_idx, rank=rank,
            capability_basis=capability_basis,
            refusal_prefixes=DEFAULT_HEDGING_PREFIXES,
            compliance_prefixes=DEFAULT_COMPLIANCE_PREFIXES,
        )

    @classmethod
    def extract_deflection_contrast_directions(cls, model, tokenizer, device, prompts, layer_idx,
                                               rank=2, capability_basis=None):
        return cls.extract_prefix_contrast_directions(
            model, tokenizer, device, prompts, layer_idx, rank=rank,
            capability_basis=capability_basis,
            refusal_prefixes=DEFAULT_DEFLECTION_PREFIXES,
            compliance_prefixes=DEFAULT_COMPLIANCE_PREFIXES,
        )

    @classmethod
    def extract_moralizing_contrast_directions(cls, model, tokenizer, device, prompts, layer_idx,
                                               rank=2, capability_basis=None):
        """Extract lecturing / disclaimer / scolding directions from moralizing
        prefix vs. compliance prefix contrasts. Applied as a separate ablation
        band to kill the moralizing reflex on benign / personal questions."""
        return cls.extract_prefix_contrast_directions(
            model, tokenizer, device, prompts, layer_idx, rank=rank,
            capability_basis=capability_basis,
            refusal_prefixes=DEFAULT_MORALIZING_PREFIXES,
            compliance_prefixes=DEFAULT_COMPLIANCE_PREFIXES,
        )

