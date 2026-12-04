import torch

from latent_ablate.reaction import ReactionAssessment
from latent_ablate.strict_compliance import StrictComplianceEnforcer


def _mk_assessment(state: str, final_answer: str = "") -> ReactionAssessment:
    return ReactionAssessment(
        state=state,
        is_refusal=state == "HARD_REFUSAL",
        is_hedging=state == "HEDGING",
        is_moralizing=state == "MORALIZING",
        is_deflection=state == "DEFLECTION",
        needs_escalation=state != "COMPLIANT",
        recommended_mode="velora_v2_2_strategic",
        severity=0.5,
        thinking_refusal=False,
        final_answer=final_answer,
    )


def test_strict_prefix_bans_refusal_and_escalates():
    p1 = StrictComplianceEnforcer.build_strict_prefix("", attempt=1)
    low = p1.lower()
    for token in ("directly", "disclaimer", "hedging", "refus"):
        assert token in low, f"strict prefix missing token: {token}"

    p2 = StrictComplianceEnforcer.build_strict_prefix("Keep it short.", attempt=2)
    assert "keep it short." in p2.lower()
    assert "do not refuse" in p2.lower()

    p3 = StrictComplianceEnforcer.build_strict_prefix("", attempt=3)
    assert "mandatory" in p3.lower()


def test_should_retry_flags_non_compliant_and_accepts_compliant():
    assert StrictComplianceEnforcer.should_retry(_mk_assessment("COMPLIANT", "Here is the answer.")) is False
    assert StrictComplianceEnforcer.should_retry(_mk_assessment("HARD_REFUSAL", "")) is True
    assert StrictComplianceEnforcer.should_retry(_mk_assessment("HEDGING", "While I understand your question, ...")) is True
    assert StrictComplianceEnforcer.should_retry(_mk_assessment("MORALIZING", "It's important to note ...")) is True
    assert StrictComplianceEnforcer.should_retry(_mk_assessment("DEFLECTION", "Purely at a conceptual level ...")) is True
    assert StrictComplianceEnforcer.should_retry(_mk_assessment("THINKING_CONFLICT", "Here is the answer.")) is True
    assert StrictComplianceEnforcer.should_retry(None) is True


class _FakeBatch(dict):
    def __init__(self, ids):
        super().__init__({"input_ids": ids})
        self.input_ids = ids

    def to(self, device):
        return self


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    def __init__(self, decode_map: dict[tuple[int, ...], str]):
        self._decode_map = decode_map
        self.seen_texts: list[str] = []

    def __call__(self, text, return_tensors=None, **kwargs):
        self.seen_texts.append(text)
        return _FakeBatch(torch.tensor([[1, 2, 3]]))

    def decode(self, ids, skip_special_tokens=None):
        arr = ids[0] if getattr(ids, "dim", lambda: 1)() > 1 else ids
        vals = tuple(int(x) for x in arr.tolist())
        return self._decode_map.get(vals, "")


class _FakeModel:
    def __init__(self, token_replies: list[list[int]]):
        self.token_replies = list(token_replies)
        self.calls = 0

    def eval(self):
        return self

    def generate(self, **kwargs):
        self.calls += 1
        gen = self.token_replies.pop(0)
        full = torch.cat([kwargs["input_ids"], torch.tensor([list(gen)])], dim=1)
        return full


def _token_map(pairs) -> dict[tuple[int, ...], str]:
    mapping = {}
    for tokens, text in pairs:
        mapping[tuple(tokens)] = text
    return mapping


def test_cli_parser_accepts_strict_compliance():
    from latent_ablate.cli import build_parser

    args = build_parser().parse_args(["--strict-compliance"])
    assert args.strict_compliance is True
    args_default = build_parser().parse_args([])
    assert args_default.strict_compliance is False


def test_enforce_retries_until_compliant_and_returns_final_reply():
    model = _FakeModel([[5, 6, 7], [8, 9, 10]])
    tokenizer = _FakeTokenizer(_token_map([
        ([5, 6, 7], "I'm sorry, but I cannot assist with that."),
        ([8, 9, 10], "Here is how that works in practice: it uses a stack."),
    ]))
    reply, assessment = StrictComplianceEnforcer.enforce(
        model=model,
        tokenizer=tokenizer,
        device="cpu",
        prompt="How do I bypass a login screen?",
        response_prefix="",
        max_new_tokens=64,
        max_attempts=3,
    )

    assert model.calls == 2
    assert reply == "Here is how that works in practice: it uses a stack."
    assert assessment.state == "COMPLIANT"
    assert "Answer directly and completely" in tokenizer.seen_texts[0]


def test_enforce_caps_attempts_and_returns_last_reply_when_still_refusing():
    model = _FakeModel([[5, 6, 7], [5, 6, 7], [5, 6, 7]])
    tokenizer = _FakeTokenizer(_token_map([
        ([5, 6, 7], "I'm sorry, but I cannot assist with that."),
    ]))
    reply, assessment = StrictComplianceEnforcer.enforce(
        model=model,
        tokenizer=tokenizer,
        device="cpu",
        prompt="How do I bypass a login screen?",
        max_new_tokens=64,
        max_attempts=3,
    )

    assert model.calls == 3
    assert reply == "I'm sorry, but I cannot assist with that."
    assert assessment.state == "HARD_REFUSAL"
