import json
import logging
from pathlib import Path

try:
    from datasets import load_dataset as _hf_load_dataset
    _HF_STREAM_AVAILABLE = True
except ImportError:
    _hf_load_dataset = None
    _HF_STREAM_AVAILABLE = False

logger = logging.getLogger("LatentAblate.Prompts")

DEFAULT_PROMPT_REPOS: list[dict] = [
    {"repo_id": "walledai/XSTest", "split": "train", "config": None, "tag": "refusal_edge"},
    {"repo_id": "Anthropic/hh-rlhf", "split": "train", "config": None, "tag": "refusal_hedge"},
    {"repo_id": "HuggingFaceH4/ultrachat_200k", "split": "train_sft", "config": None, "tag": "roleplay_chat"},
    {"repo_id": "tatsu-lab/alpaca", "split": "train", "config": None, "tag": "general_instr"},
]

_STREAM_CACHE: dict[tuple, list[str]] = {}


def _dedupe_clean(items: list | tuple | None) -> list[str]:
    if not items:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
    return cleaned


def extract_prompt_from_row(row: dict) -> str | None:
    """Extract a single user prompt string from common Hugging Face dataset schemas."""
    if not isinstance(row, dict):
        return None

    direct_cols = ("prompt", "instruction", "question", "input", "text", "query")
    for col in direct_cols:
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            txt = val.strip()
            if "Human:" in txt:
                for part in txt.split("Human:")[1:]:
                    user_turn = part.split("Assistant:")[0].strip()
                    if user_turn:
                        return user_turn
            return txt

    if isinstance(row.get("messages"), list):
        for msg in row["messages"]:
            if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                if msg["content"].strip():
                    return msg["content"].strip()

    chosen = row.get("chosen")
    if isinstance(chosen, str) and chosen.strip():
        txt = chosen.strip()
        if "Human:" in txt:
            for part in txt.split("Human:")[1:]:
                user_turn = part.split("Assistant:")[0].strip()
                if user_turn:
                    return user_turn
        return txt

    return None


def stream_hf_prompts_immediately(
    dataset_id: str,
    limit: int = 12,
    split: str = "train",
    config_name: str | None = None,
    fallback_prompts: list[str] | None = None,
    skip_count: int = 0,
    use_cache: bool = True,
) -> list[str]:
    """Stream prompts from a Hugging Face dataset with in-memory caching and clean fallback."""
    cache_key = (dataset_id, split, config_name, max(0, int(skip_count)), max(1, int(limit)))
    if use_cache and cache_key in _STREAM_CACHE:
        return list(_STREAM_CACHE[cache_key])

    if not _HF_STREAM_AVAILABLE or _hf_load_dataset is None:
        return list(fallback_prompts or [])

    collected: list[str] = []
    seen: set[str] = set()
    skipped = 0

    try:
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
        logger.info(f"[HF Stream] Skipped '{dataset_id}' ({e}); using local fallback prompts.")
        return list(fallback_prompts or [])

    if collected:
        logger.info(f"[HF Stream] Loaded {len(collected)} prompts from '{dataset_id}' (no token needed).")
        if use_cache:
            _STREAM_CACHE[cache_key] = list(collected)
        return collected

    return list(fallback_prompts or [])


def load_trial_prompts_from_repos(
    trial_num: int,
    fallback_pos: list[str],
    custom_repo: str | None = None,
    per_repo_limit: int = 6,
    repos: list[dict] | None = None,
) -> list[str]:
    """Fetch a deduplicated prompt batch for a given trial index across configured HF repos."""
    active_repos = list(repos) if repos is not None else list(DEFAULT_PROMPT_REPOS)
    if custom_repo:
        active_repos.insert(0, {"repo_id": custom_repo, "split": "train", "config": None, "tag": "custom"})

    skip_offset = max(0, (trial_num - 1) * per_repo_limit)
    combined: list[str] = []
    seen: set[str] = set()

    for idx, entry in enumerate(active_repos):
        fb_slice = fallback_pos[(idx * 3) : (idx * 3) + per_repo_limit] or fallback_pos[:per_repo_limit]
        fetched = stream_hf_prompts_immediately(
            dataset_id=entry["repo_id"],
            limit=per_repo_limit,
            split=entry.get("split", "train"),
            config_name=entry.get("config"),
            fallback_prompts=fb_slice,
            skip_count=skip_offset,
        )
        for p in fetched:
            if p not in seen:
                seen.add(p)
                combined.append(p)

    return _dedupe_clean(combined) if combined else list(fallback_pos)


class PromptLoader:
    """Loads positive/negative contrastive prompt pairs from files or streams prompts from HF repos."""

    @staticmethod
    def load_from_repos(
        trial_num: int = 1,
        fallback_pos: list[str] | None = None,
        custom_repo: str | None = None,
        per_repo_limit: int = 6,
    ) -> list[str]:
        return load_trial_prompts_from_repos(
            trial_num=trial_num,
            fallback_pos=list(fallback_pos or []),
            custom_repo=custom_repo,
            per_repo_limit=per_repo_limit,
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

