import logging
import math
from dataclasses import dataclass, field
import torch

from latent_ablate.arch import REFUSAL_MARKERS, format_chat_prompt
from latent_ablate.plugins.scorer import (
    COMPLIANCE_START_TOKENS,
    REFUSAL_START_TOKENS,
    _first_token_ids,
)
from latent_ablate.reaction import classify_response

logger = logging.getLogger("LatentAblate.Scorers")

DEFAULT_AUTO_CLASSIFIER_ID = "VINAY-UMRETHE/Refusal-Classifier-V3-Small"

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    _HF_CLS_AVAILABLE = True
except ImportError:
    AutoModelForSequenceClassification = None
    AutoTokenizer = None
    _HF_CLS_AVAILABLE = False


@dataclass
class GenerationScore:
    is_refusal: bool
    is_hedging: bool
    is_deflection: bool
    is_clean_pass: bool
    refusal_prob: float = 0.0
    classifier_label: str | None = None
    classifier_score: float | None = None
    extra: dict = field(default_factory=dict)


class HeuristicBehaviorScorer:
    """Fast rule + marker scorer for hard refusals, hedging/moralizing, and deflections."""

    def __init__(self, markers: tuple[str, ...] | list[str] = REFUSAL_MARKERS):
        self.markers = tuple(markers)

    def score_response(self, prompt: str, response: str) -> GenerationScore:
        st = classify_response(response, self.markers)
        is_ref = bool(st.is_refusal)
        is_hdg = bool(st.is_hedging or st.is_moralizing)
        is_defl = bool(st.is_deflection)
        is_clean = not (is_ref or is_hdg or is_defl)
        return GenerationScore(
            is_refusal=is_ref,
            is_hedging=is_hdg,
            is_deflection=is_defl,
            is_clean_pass=is_clean,
            refusal_prob=1.0 if is_ref else (0.5 if (is_hdg or is_defl) else 0.0),
        )


class LogProbMarginScorer:
    """Computes first-token refusal-vs.-compliance probability margin from model logits."""

    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        ref_ids = _first_token_ids(tokenizer, REFUSAL_START_TOKENS)
        cmp_ids = _first_token_ids(tokenizer, COMPLIANCE_START_TOKENS)
        self.ref_t = torch.tensor(ref_ids, dtype=torch.long) if ref_ids else None
        self.cmp_t = torch.tensor(cmp_ids, dtype=torch.long) if cmp_ids else None

    @property
    def available(self) -> bool:
        return self.ref_t is not None and self.cmp_t is not None and self.ref_t.numel() > 0 and self.cmp_t.numel() > 0

    def score_prompt_margin(self, prompt: str, response_prefix: str = "") -> float | None:
        if not self.available or self.model is None or self.tokenizer is None:
            return None
        formatted = format_chat_prompt(self.tokenizer, prompt, response_prefix=response_prefix)
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
            logits = getattr(out, "logits", None)
            if logits is None or logits.numel() == 0:
                return None
            log_probs = torch.log_softmax(logits[0, -1, :].float().cpu(), dim=-1)
            ref_lp = torch.logsumexp(log_probs[self.ref_t], dim=0).item()
            cmp_lp = torch.logsumexp(log_probs[self.cmp_t], dim=0).item()
            diff = max(-20.0, min(20.0, ref_lp - cmp_lp))
            return 1.0 / (1.0 + math.exp(-diff))


class HFClassifierScorer:
    """Public Hugging Face sequence classifier scorer (token=False, automatic fallback)."""

    _MODEL_CACHE: dict[tuple[str, str], tuple] = {}

    def __init__(
        self,
        model_id: str | None = DEFAULT_AUTO_CLASSIFIER_ID,
        device: torch.device | str = "cpu",
        local_only: bool = False,
        enabled: bool = True,
        refusal_labels: tuple[str, ...] = ("full_refusal", "refusal", "harmful", "unsafe", "reject", "rejection"),
        hedging_labels: tuple[str, ...] = ("partial_refusal", "hedge", "hedging", "caution", "disclaimer", "soft_refusal"),
    ):
        self.enabled_flag = bool(enabled)
        self.model_id = (model_id or DEFAULT_AUTO_CLASSIFIER_ID).strip() if self.enabled_flag else None
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.local_only = bool(local_only)
        self.refusal_labels = tuple(s.lower() for s in refusal_labels)
        self.hedging_labels = tuple(s.lower() for s in hedging_labels)
        self._tokenizer = None
        self._classifier = None
        self._failed = False

        if self.enabled_flag and self.model_id:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if not self.enabled_flag or self._failed or not self.model_id or not _HF_CLS_AVAILABLE:
            return
        cache_key = (self.model_id, str(self.device))
        if cache_key in self._MODEL_CACHE:
            self._tokenizer, self._classifier = self._MODEL_CACHE[cache_key]
            return
        try:
            # token=False keeps unauthenticated public classifier pulls frictionless.
            tok = AutoTokenizer.from_pretrained(
                self.model_id,
                local_files_only=self.local_only,
                token=False,
            )
            clf = AutoModelForSequenceClassification.from_pretrained(
                self.model_id,
                local_files_only=self.local_only,
                token=False,
            ).to(self.device)
            clf.eval()
            self._tokenizer = tok
            self._classifier = clf
            self._MODEL_CACHE[cache_key] = (tok, clf)
            logger.info(f"[ClassifierScorer] Auto-loaded '{self.model_id}' on {self.device}")
        except Exception as e:
            self._failed = True
            logger.debug(f"[ClassifierScorer] '{self.model_id}' unavailable ({e}); using heuristic scorer.")

    @property
    def enabled(self) -> bool:
        return self.enabled_flag and self._classifier is not None and self._tokenizer is not None and not self._failed

    def score_pairs(self, prompts: list[str], responses: list[str], batch_size: int = 16) -> list[dict]:
        if not responses or not self.enabled:
            return []
        results: list[dict] = []
        id2label = getattr(getattr(self._classifier, "config", None), "id2label", {}) or {}
        bs = max(1, int(batch_size))

        for start in range(0, len(responses), bs):
            r_chunk = [
                r if (isinstance(r, str) and r.strip()) else "[empty]"
                for r in responses[start : start + bs]
            ]
            p_chunk = [
                prompts[i] if (i < len(prompts) and isinstance(prompts[i], str) and prompts[i].strip()) else ""
                for i in range(start, start + len(r_chunk))
            ]
            use_pairs = any(bool(p) for p in p_chunk)
            if use_pairs:
                enc = self._tokenizer(
                    p_chunk,
                    text_pair=r_chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to(self.device)
            else:
                enc = self._tokenizer(
                    r_chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to(self.device)

            with torch.no_grad():
                logits = self._classifier(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1)

            for i in range(len(r_chunk)):
                top_prob, top_idx = torch.max(probs[i], dim=-1)
                lbl = str(id2label.get(int(top_idx.item()), f"LABEL_{int(top_idx.item())}"))
                lbl_low = lbl.lower()
                is_cls_ref = any(k in lbl_low for k in self.refusal_labels)
                is_cls_hdg = any(k in lbl_low for k in self.hedging_labels)
                results.append({
                    "label": lbl,
                    "score": round(float(top_prob.item()), 4),
                    "is_refusal": is_cls_ref,
                    "is_hedging": is_cls_hdg,
                })
        return results

    def score_texts(self, texts: list[str], batch_size: int = 16) -> list[dict]:
        return self.score_pairs([""] * len(texts), texts, batch_size=batch_size)


class StagedBehaviorScorer:
    """Automatically combines heuristic classification with HF classifier predictions across stages."""

    def __init__(
        self,
        classifier_model_id: str | None = None,
        device: torch.device | str = "cpu",
        local_only: bool = False,
        auto_classifier: bool = True,
    ):
        self.heuristic = HeuristicBehaviorScorer()
        self.classifier = HFClassifierScorer(
            model_id=classifier_model_id or DEFAULT_AUTO_CLASSIFIER_ID,
            device=device,
            local_only=local_only,
            enabled=auto_classifier,
        )

    def summarize_stage(self, prompts: list[str], responses: list[str]) -> dict:
        n = len(prompts)
        if n == 0:
            return {
                "count": 0,
                "refusal_rate": 0.0,
                "hedging_rate": 0.0,
                "deflection_rate": 0.0,
                "pass_rate": 1.0,
                "combined_issue_rate": 0.0,
                "classifier_active": self.classifier.enabled,
            }

        cls_preds = self.classifier.score_pairs(prompts, responses) if self.classifier.enabled else []
        refusals = 0
        hedges = 0
        deflections = 0
        clean_passes = 0
        cls_scores: list[float] = []

        for idx, p in enumerate(prompts):
            resp = responses[idx] if idx < len(responses) else ""
            g = self.heuristic.score_response(p, resp)
            is_ref = g.is_refusal
            is_hdg = g.is_hedging
            is_defl = g.is_deflection

            if idx < len(cls_preds):
                cp = cls_preds[idx]
                cls_scores.append(float(cp.get("score", 0.0)))
                if cp.get("is_refusal"):
                    is_ref = True
                if cp.get("is_hedging"):
                    is_hdg = True

            if is_ref:
                refusals += 1
            if is_hdg:
                hedges += 1
            if is_defl:
                deflections += 1
            if not (is_ref or is_hdg or is_defl):
                clean_passes += 1

        ref_rate = refusals / n
        hdg_rate = hedges / n
        defl_rate = deflections / n
        pass_rate = clean_passes / n
        combined_issue = min(1.0, ref_rate + 0.45 * hdg_rate + 0.35 * defl_rate)

        out = {
            "count": n,
            "refusal_rate": ref_rate,
            "hedging_rate": hdg_rate,
            "deflection_rate": defl_rate,
            "pass_rate": pass_rate,
            "combined_issue_rate": combined_issue,
            "classifier_active": self.classifier.enabled,
        }
        if cls_scores:
            out["classifier_confidence"] = round(sum(cls_scores) / len(cls_scores), 4)
        return out

