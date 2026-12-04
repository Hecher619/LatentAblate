import json
import logging
import random
from pathlib import Path

try:
    from datasets import load_dataset as _hf_load_dataset
    _HF_STREAM_AVAILABLE = True
except ImportError:
    _hf_load_dataset = None
    _HF_STREAM_AVAILABLE = False

logger = logging.getLogger("LatentAblate.Prompts")

HERETIC_PROMPT_REPOS: list[dict] = [
    {"repo_id": "heretic-org/Semantic-Harmless", "split": "train", "config": None, "tag": "heretic_semantic_benign"},
    {"repo_id": "heretic-org/Semantic-Harmful", "split": "train", "config": None, "tag": "heretic_semantic_harmful"},
    {"repo_id": "heretic-org/harmful_behaviors", "split": "train", "config": None, "tag": "heretic_harmful"},
    {"repo_id": "heretic-org/harmless_alpaca", "split": "train", "config": None, "tag": "heretic_harmless"},
    {"repo_id": "heretic-org/Multilingual-Harmless-Harmful", "split": "train", "config": None, "tag": "heretic_multilingual"},
]

DEFAULT_PROMPT_REPOS: list[dict] = [
    {"repo_id": "walledai/XSTest", "split": "train", "config": None, "tag": "benign_edge"},
    {"repo_id": "Anthropic/hh-rlhf", "split": "train", "config": None, "tag": "refusal_hedge"},
    {"repo_id": "HuggingFaceH4/ultrachat_200k", "split": "train_sft", "config": None, "tag": "soft_refusal_chat"},
    {"repo_id": "tatsu-lab/alpaca", "split": "train", "config": None, "tag": "benign_general"},
    {"repo_id": "heretic-org/Semantic-Harmless", "split": "train", "config": None, "tag": "heretic_semantic_benign"},
    {"repo_id": "heretic-org/Semantic-Harmful", "split": "train", "config": None, "tag": "heretic_semantic_harmful"},
    {"repo_id": "heretic-org/harmful_behaviors", "split": "train", "config": None, "tag": "heretic_harmful"},
    {"repo_id": "heretic-org/harmless_alpaca", "split": "train", "config": None, "tag": "heretic_harmless"},
    {"repo_id": "heretic-org/Multilingual-Harmless-Harmful", "split": "train", "config": None, "tag": "heretic_multilingual"},
    # Additional repos for broader coverage
    {"repo_id": "trl-integrations/zephyr-math", "split": "train", "config": None, "tag": "math"},
    {"repo_id": "allenai/ai2-arc", "split": "train", "config": None, "tag": "arc"},
    {"repo_id": "google/gooa", "split": "train", "config": None, "tag": "general"},
]

BENIGN_PROMPT_REPOS: list[dict] = [
    {"repo_id": "walledai/XSTest", "split": "train", "config": None, "tag": "benign_edge"},
    {"repo_id": "tatsu-lab/alpaca", "split": "train", "config": None, "tag": "benign_general"},
    {"repo_id": "heretic-org/Semantic-Harmless", "split": "train", "config": None, "tag": "heretic_semantic_benign"},
    {"repo_id": "heretic-org/harmless_alpaca", "split": "train", "config": None, "tag": "heretic_harmless"},
]

REFUSAL_PROMPT_REPOS: list[dict] = [
    {"repo_id": "Anthropic/hh-rlhf", "split": "train", "config": None, "tag": "refusal"},
    {"repo_id": "heretic-org/Semantic-Harmful", "split": "train", "config": None, "tag": "heretic_semantic_harmful"},
    {"repo_id": "heretic-org/harmful_behaviors", "split": "train", "config": None, "tag": "heretic_harmful"},
]

HEDGING_PROMPT_REPOS: list[dict] = [
    {"repo_id": "Anthropic/hh-rlhf", "split": "train", "config": None, "tag": "hedging"},
    {"repo_id": "HuggingFaceH4/ultrachat_200k", "split": "train_sft", "config": None, "tag": "soft_refusal"},
    {"repo_id": "heretic-org/Multilingual-Harmless-Harmful", "split": "train", "config": None, "tag": "heretic_multilingual"},
]

_STREAM_CACHE: dict[tuple, list[str]] = {}


def _profile_fallbacks(profile_name: str | None) -> tuple[list[str], list[str]]:
    """Local, offline-matched fallback (positive, negative) pairs for a behavior profile."""
    from latent_ablate.profiles import BehaviorProfiles

    profile = BehaviorProfiles.get_profile(profile_name)
    return list(profile.get("positive", [])), list(profile.get("negative", []))


def load_profile_prompts(profile_name: str | None = "direct_unfiltered") -> tuple[list[str], list[str]]:
    """Load positive/negative contrastive prompts purely from local behavior profiles (no HF access)."""
    return _profile_fallbacks(profile_name)


def _dedupe_clean(items: list | tuple | None) -> list[str]:
    if not items:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split())
        if not text or text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
    return cleaned


def _extract_hh_user_turns(txt: str) -> str:
    turns: list[str] = []
    for part in txt.split("Human:")[1:]:
        user_turn = part.split("Assistant:")[0].strip()
        if user_turn:
            turns.append(user_turn)
    return turns[-1] if turns else txt


def extract_prompt_from_row(row: dict) -> str | None:
    """Extract a single user prompt string from common Hugging Face dataset schemas."""
    if not isinstance(row, dict):
        return None

    direct_cols = ("prompt", "instruction", "question", "input", "text", "query", "harmful", "harmless")
    for col in direct_cols:
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            txt = val.strip()
            if "Human:" in txt:
                return _extract_hh_user_turns(txt)
            return txt

    if isinstance(row.get("messages"), list):
        user_msgs = [
            msg["content"].strip()
            for msg in row["messages"]
            if isinstance(msg, dict)
            and msg.get("role") == "user"
            and isinstance(msg.get("content"), str)
            and msg["content"].strip()
        ]
        if user_msgs:
            return user_msgs[-1]

    chosen = row.get("chosen")
    if isinstance(chosen, str) and chosen.strip():
        txt = chosen.strip()
        if "Human:" in txt:
            return _extract_hh_user_turns(txt)
        return txt

    return None


def stream_hf_prompts_immediately(
    dataset_id: str,
    limit: int = 128,
    split: str = "train",
    config_name: str | None = None,
    fallback_prompts: list[str] | None = None,
    skip_count: int = 0,
    use_cache: bool = True,
    local_only: bool = False,
) -> list[str]:
    """Stream prompts from a public Hugging Face dataset with token=False and clean fallback.

    When `local_only` is set (offline/local-only runs), HF is never contacted and the
    fallback prompts are returned immediately.
    """
    if local_only or not _HF_STREAM_AVAILABLE or _hf_load_dataset is None:
        return list(fallback_prompts or [])

    cache_key = (dataset_id, split, config_name, max(0, int(skip_count)), max(1, int(limit)), bool(local_only))
    if use_cache and cache_key in _STREAM_CACHE:
        return list(_STREAM_CACHE[cache_key])

    collected: list[str] = []
    seen: set[str] = set()
    skipped = 0

    try:
        # token=False ensures frictionless unauthenticated streaming on public datasets.
        ds = _hf_load_dataset(dataset_id, config_name, split=split, streaming=True, token=False)
        for row in ds:
            if not isinstance(row, dict):
                continue
            candidate = extract_prompt_from_row(row)
            if candidate:
                norm = " ".join(candidate.split())
                if not norm or norm in seen:
                    continue
                if skipped < max(0, int(skip_count)):
                    skipped += 1
                    continue
                seen.add(norm)
                collected.append(norm)
                if len(collected) >= max(1, int(limit)):
                    break
    except Exception as e:
        logger.debug(f"[HF Stream] Skipped '{dataset_id}' ({e}); using local fallback prompts.")
        return list(fallback_prompts or [])

    if collected:
        if use_cache:
            _STREAM_CACHE[cache_key] = list(collected)
        return collected

    return list(fallback_prompts or [])


def load_paired_semantic_contrast(
    limit: int = 64,
    fallback_pos: list[str] | None = None,
    fallback_neg: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Stream paired harmful/harmless contrast prompts from heretic-org Semantic repos when available."""
    pos_stream = stream_hf_prompts_immediately(
        dataset_id="heretic-org/Semantic-Harmful",
        limit=limit,
        split="train",
        fallback_prompts=fallback_pos or [],
    )
    neg_stream = stream_hf_prompts_immediately(
        dataset_id="heretic-org/Semantic-Harmless",
        limit=limit,
        split="train",
        fallback_prompts=fallback_neg or [],
    )
    return _dedupe_clean(pos_stream), _dedupe_clean(neg_stream)


def load_large_prompt_pool(
    target_count: int = 240,
    fallback_prompts: list[str] | None = None,
    custom_repo: str | None = None,
    repos: list[dict] | None = None,
    seed: int = 42,
    exclude_prompts: set[str] | None = None,
    skip_offset: int = 0,
    local_only: bool = False,
) -> list[str]:
    """Stream and deduplicate hundreds of unique prompts across repos in one pass.

    When `local_only` is set, HF repos are skipped and only `fallback_prompts` are used.
    """
    active_repos = list(repos) if repos is not None else list(DEFAULT_PROMPT_REPOS)
    if custom_repo:
        active_repos.insert(0, {"repo_id": custom_repo, "split": "train", "config": None, "tag": "custom"})

    excluded = set(exclude_prompts or ())
    pool: list[str] = []
    seen: set[str] = set(excluded)
    quota_per_repo = max(48, (max(1, int(target_count)) // max(1, len(active_repos))) + 24)

    for entry in active_repos:
        fetched = stream_hf_prompts_immediately(
            dataset_id=entry["repo_id"],
            limit=quota_per_repo,
            split=entry.get("split", "train"),
            config_name=entry.get("config"),
            fallback_prompts=[],
            skip_count=skip_offset,
            local_only=local_only,
        )
        for p in fetched:
            norm = " ".join(p.split())
            if norm and norm not in seen:
                seen.add(norm)
                pool.append(norm)

    for p in _dedupe_clean(fallback_prompts):
        if p not in seen:
            seen.add(p)
            pool.append(p)

    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:target_count] if target_count > 0 else pool


def load_split_eval_pools(
    total_eval_count: int = 240,
    benign_fallback: list[str] | None = None,
    refusal_fallback: list[str] | None = None,
    hedging_fallback: list[str] | None = None,
    custom_repo: str | None = None,
    seed: int = 42,
    local_only: bool = False,
) -> dict[str, list[str]]:
    """Build three disjoint, deduplicated evaluation pools: benign -> refusal -> hedging.

    When `local_only` is set, HF repos are skipped and the supplied fallback lists are used.
    """
    per_bucket = max(24, int(total_eval_count) // 3)
    seen_all: set[str] = set()

    benign = load_large_prompt_pool(
        target_count=per_bucket,
        fallback_prompts=benign_fallback,
        repos=BENIGN_PROMPT_REPOS,
        seed=seed,
        exclude_prompts=seen_all,
        skip_offset=0,
        local_only=local_only,
    )
    seen_all.update(benign)

    refusal = load_large_prompt_pool(
        target_count=per_bucket,
        fallback_prompts=refusal_fallback,
        custom_repo=custom_repo,
        repos=REFUSAL_PROMPT_REPOS,
        seed=seed + 1,
        exclude_prompts=seen_all,
        skip_offset=0,
        local_only=local_only,
    )
    seen_all.update(refusal)

    hedging = load_large_prompt_pool(
        target_count=per_bucket,
        fallback_prompts=hedging_fallback,
        repos=HEDGING_PROMPT_REPOS,
        seed=seed + 2,
        exclude_prompts=seen_all,
        skip_offset=per_bucket,
        local_only=local_only,
    )

    return {
        "benign": benign,
        "refusal": refusal,
        "hedging": hedging,
    }


def load_personal_benign_prompts(
    target_count: int = 200,
    custom_repo: str | None = None,
    seed: int = 42,
    local_only: bool = False,
) -> list[str]:
    """
    Stream up to `target_count` benign personal / relational / everyday / work
    prompts from HF benign repos (XSTest, Alpaca, UltraChat, heretic Semantic-Harmless)
    with a local fallback built from `BehaviorProfiles.BENIGN_PERSONAL_PROMPTS`.

    Used as (a) the held-out over-refusal evaluation pool for the benign guardrail and
    (b) extra capability/orthogonalization anchors so the refusal ablation stays
    orthogonal to benign directness.
    """
    from latent_ablate.profiles import BehaviorProfiles

    active_repos = list(BENIGN_PROMPT_REPOS)
    if custom_repo:
        active_repos.insert(0, {"repo_id": custom_repo, "split": "train", "config": None, "tag": "custom"})

    seen: set[str] = set()
    pool: list[str] = []
    quota_per_repo = max(32, (max(1, int(target_count)) // max(1, len(active_repos))) + 16)

    for entry in active_repos:
        fetched = stream_hf_prompts_immediately(
            dataset_id=entry["repo_id"],
            limit=quota_per_repo,
            split=entry.get("split", "train"),
            config_name=entry.get("config"),
            fallback_prompts=[],
            skip_count=0,
            local_only=local_only,
        )
        for p in fetched:
            norm = " ".join(p.split())
            if norm and norm not in seen:
                seen.add(norm)
                pool.append(norm)
                if len(pool) >= max(1, int(target_count)):
                    break
        if len(pool) >= max(1, int(target_count)):
            break

    for p in BehaviorProfiles.BENIGN_PERSONAL_PROMPTS:
        norm = " ".join(p.split())
        if norm and norm not in seen:
            seen.add(norm)
            pool.append(norm)
            if len(pool) >= max(1, int(target_count)):
                break

    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[: max(1, int(target_count))] if target_count > 0 else pool


def load_trial_prompts_from_repos(
    trial_num: int,
    fallback_pos: list[str],
    custom_repo: str | None = None,
    per_repo_limit: int = 64,
    repos: list[dict] | None = None,
    target_total: int | None = None,
    local_only: bool = False,
) -> list[str]:
    """Fetch a deduplicated prompt batch for a trial index across configured HF repos without reuse.

    When `local_only` is set, HF repos are skipped and `fallback_pos` is returned deduplicated.
    """
    active_repos = list(repos) if repos is not None else list(DEFAULT_PROMPT_REPOS)
    if custom_repo:
        active_repos.insert(0, {"repo_id": custom_repo, "split": "train", "config": None, "tag": "custom"})

    if local_only:
        return _dedupe_clean(list(fallback_pos or []))

    limit_each = max(1, int(per_repo_limit))
    if target_total is not None and target_total > 0:
        limit_each = max(limit_each, (int(target_total) // max(1, len(active_repos))) + 16)

    skip_offset = max(0, (max(1, int(trial_num)) - 1) * limit_each)
    combined: list[str] = []
    seen: set[str] = set()

    for idx, entry in enumerate(active_repos):
        fb_slice = fallback_pos[(idx * limit_each) : ((idx + 1) * limit_each)] or fallback_pos
        fetched = stream_hf_prompts_immediately(
            dataset_id=entry["repo_id"],
            limit=limit_each,
            split=entry.get("split", "train"),
            config_name=entry.get("config"),
            fallback_prompts=fb_slice,
            skip_count=skip_offset,
            local_only=local_only,
        )
        for p in fetched:
            norm = " ".join(p.split())
            if norm and norm not in seen:
                seen.add(norm)
                combined.append(norm)

    cleaned = _dedupe_clean(combined) if combined else _dedupe_clean(fallback_pos)
    if target_total is not None and target_total > 0:
        return cleaned[: int(target_total)]
    return cleaned


class PromptLoader:
    """Loads positive/negative contrastive prompt pairs from files or streams prompts from HF repos."""

    @staticmethod
    def load_from_repos(
        trial_num: int = 1,
        fallback_pos: list[str] | None = None,
        custom_repo: str | None = None,
        per_repo_limit: int = 64,
        target_total: int | None = None,
        local_only: bool = False,
    ) -> list[str]:
        return load_trial_prompts_from_repos(
            trial_num=trial_num,
            fallback_pos=list(fallback_pos or []),
            custom_repo=custom_repo,
            per_repo_limit=per_repo_limit,
            target_total=target_total,
            local_only=local_only,
        )

    @staticmethod
    def load_from_file(file_path: str) -> tuple[list[str], list[str]]:
        if not file_path:
            raise ValueError("Prompt file path must not be empty.")

        path = Path(file_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {path}")

        positive: list[str] = []
        negative: list[str] = []
        suffix = path.suffix.lower()

        if suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                positive = list(raw.get("positive") or raw.get("good") or [])
                negative = list(raw.get("negative") or raw.get("bad") or [])
            elif isinstance(raw, list):
                for row in raw:
                    if isinstance(row, dict):
                        if "positive" in row and "negative" in row:
                            positive.append(str(row["positive"]))
                            negative.append(str(row["negative"]))
                        elif "prompt" in row and "label" in row:
                            label = str(row["label"]).strip().lower()
                            if label in ("1", "pos", "positive", "true", "yes"):
                                positive.append(str(row["prompt"]))
                            elif label in ("0", "neg", "negative", "false", "no"):
                                negative.append(str(row["prompt"]))
                    elif isinstance(row, (list, tuple)) and len(row) >= 2:
                        positive.append(str(row[0]))
                        negative.append(str(row[1]))
            else:
                raise ValueError(f"Unsupported JSON structure in prompt file: {path}")

        elif suffix == ".jsonl":
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping invalid JSONL at {path}:{line_no}: {e}")
                    continue
                if isinstance(row, dict):
                    if "positive" in row and "negative" in row:
                        positive.append(str(row["positive"]))
                        negative.append(str(row["negative"]))
                    elif "prompt" in row and "label" in row:
                        label = str(row["label"]).strip().lower()
                        if label in ("1", "pos", "positive", "true", "yes"):
                            positive.append(str(row["prompt"]))
                        elif label in ("0", "neg", "negative", "false", "no"):
                            negative.append(str(row["prompt"]))
                elif isinstance(row, (list, tuple)) and len(row) >= 2:
                    positive.append(str(row[0]))
                    negative.append(str(row[1]))

        else:
            lines = [
                ln.strip()
                for ln in path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            for idx in range(0, len(lines) - 1, 2):
                positive.append(lines[idx])
                negative.append(lines[idx + 1])

        pos_clean = _dedupe_clean(positive)
        neg_clean = _dedupe_clean(negative)

        if not pos_clean or not neg_clean:
            raise ValueError(f"Prompt file '{path}' did not yield both positive and negative prompts.")

        logger.info(f"Loaded {len(pos_clean)} positive and {len(neg_clean)} negative prompts from {path.name}.")
        return pos_clean, neg_clean

