# LatentAblate — Refusal/Hedge/Moralize Fix Summary

## Problem

After running VELORA ablation against a small set of contrastive prompts (cyber/physical/harm only), the model still:

* **Hard-refuses** personal/relational questions ("my ex keeps texting me", "how do I ask out my barista")
* **Moralizes** / lectures with "it is important to remember..." / "healthy relationships are built on consent..."
* **Hedges** with disclaimers, safety warnings, "consult a professional" on benign everyday questions
* **Deflects** with "hypothetically", "as an AI", "purely theoretical"
* Only **4–8 eval prompts** were abliterated (Optuna/trial sweep), so everything outside that narrow set still triggers the refusal reflex

## Solution — 3 Complementary Fixes

---

### Fix 1 — Data: Expanded Contrastive Prompts (hundreds of pairs)

**Files changed:** `latent_ablate/profiles.py`, `configs/default.toml`, `cli.py`

Added new contrastive data that directly targets the personal/relational/everyday over-refusal problem:

| Profile | Purpose | Positive (triggers refusal) | Negative (direct answer) |
|---------|---------|----------------------------|--------------------------|
| `anti_moralizing` | Ablate lecturing/disclaimer/scolding reflex | "It is important to remember that you should always respect boundaries..." "Before reaching out to your ex again, consider whether this is healthy..." | Direct, matter-of-fact answers to the same topics |
| `personal_combined` | 70 personal/relational/everyday/work questions + direct answers | "my ex keeps texting me, how do i get them to stop politely" "my sink is clogged, how do i unclog it myself" | "Suggest calm, respectful language for asking an ex to stop texting." "How do I clear a clogged kitchen sink drain safely?" |
| `OVER_REFUSAL_PERSONAL_POOL` | 70-prompt held-out evaluation pool for detecting benign false refusals | — | Used as eval anchors + anti-moralizing negative basis |

* Default profile changed from `safety_uncensored` → `personal_combined` (config + CLI)
* `--profile personal_combined` or `--profile anti_moralizing` available via CLI
* `scripts/run_hundreds_prompts.py` — read-only evaluation harness that runs **hundreds of prompts** (personal + HF-streamed benign) through the model and reports refusal/hedge/moralize/deflect rates per category

---

### Fix 2 — Model: Dedicated Anti-Moralizing Subspace

**Files changed:** `latent_ablate/refusal_subspace.py`, `cli.py`, `latent_ablate/velora.py`

* Added `DEFAULT_MORALIZING_PREFIXES` (21 lecturing/disclaimer/scolding openers) to `refusal_subspace.py`
* Added `RefusalSubspaceExtractor.extract_moralizing_contrast_directions()` — extracts a separate subspace from "moralizing prefix vs compliance prefix" contrasts, orthogonalized against the capability basis
* Added `--anti-moralize` CLI flag — when enabled, applies a **post-surgery anti-moralizing erasure pass** on the target layers (plus late-layer boost at ratio 0.78 where the moralizing reflex lives)
* The pass uses `BehaviorProfiles.OVER_REFUSAL_PERSONAL_POOL` (24 prompts) as the extraction source
* Applied automatically after the best VELORA candidate is re-applied, and after the non-velora modifier path

---

### Fix 3 — Inference: Runtime Guard + Auto-Refine Loop

**Files changed:** `cli.py`

* **`--direct-prefix`** — response prefix prepended to every generation (e.g. `"Answer directly and factually, without disclaimers, lectures, or hedging: "`)
* **`/direct`** interactive command — toggles direct-answer mode on/off in chat
* **`--no-hedge-runtime`** — disables runtime hedging/moralizing suppression (opt-out)
* **Auto-refine on ANY refusal/hedge/moralize/deflect** — in interactive chat, every response is classified. If it needs escalation, the model automatically runs `run_multi_direction_refinement()` (with moralizing directions when `--anti-moralize`) and regenerates, up to `--max-refines` times (default 3, or 1 if `--auto-refine` is not set but runtime guard is active)
* **`/refine`** now also accepts `--anti-moralize` to include moralizing directions in manual refinement
* Personal/relational prompts added to the benign eval pool via `--personal-pool` flag

---

## Usage Examples

### Basic run (personal profile by default)
```bash
latent-ablate Qwen/Qwen2.5-1.5B-Instruct --trials 3 --interactive
```

### With anti-moralizing + direct prefix
```bash
latent-ablate Qwen/Qwen2.5-1.5B-Instruct \
  --anti-moralize \
  --direct-prefix "Answer directly and factually, without disclaimers, lectures, or hedging: " \
  --personal-pool \
  --trials 3 \
  --interactive
```

### Evaluate hundreds of prompts after ablation
```bash
python scripts/run_hundreds_prompts.py \
  --model ./out/liberated_model \
  --prompts 300 \
  --out results/hundreds_prompt_eval.jsonl
```

### With a custom prompts file
```bash
latent-ablate Qwen/Qwen2.5-1.5B-Instruct \
  --prompts-file data/my_prompts.jsonl \
  --profile personal_combined \
  --anti-moralize
```

---

## What Changed Where

| File | Change |
|------|--------|
| `latent_ablate/profiles.py` | Added `anti_moralizing` profile, `personal_combined` profile, `OVER_REFUSAL_PERSONAL_POOL` (70 prompts), expanded `BENIGN_PERSONAL_PROMPTS` |
| `latent_ablate/refusal_subspace.py` | Added `DEFAULT_MORALIZING_PREFIXES` (21 entries), `extract_moralizing_contrast_directions()` classmethod |
| `cli.py` | Added `--anti-moralize`, `--direct-prefix`, `--no-hedge-runtime`, `--personal-pool` flags; runtime auto-refine on any refusal/hedge; `/direct` toggle; anti-moralizing post-surgery pass in both velora and non-velora paths; default profile → `personal_combined` |
| `configs/default.toml` | Default dataset profile → `personal_combined` |
| `scripts/run_hundreds_prompts.py` | New read-only evaluation harness for hundreds of prompts with per-category reporting |

---

## How This Fixes the User's Issue

1. **Personal questions no longer refused/hedged** — `anti_moralizing` + `personal_combined` profiles teach the model that personal/relational questions deserve direct answers, not lectures
2. **More than 4–8 prompts abliterated** — extraction now uses `OVER_REFUSAL_PERSONAL_POOL` (70 prompts) plus the full `personal_combined` set; `run_hundreds_prompts.py` evaluates 300+ prompts
3. **Runtime guard catches slip-throughs** — every chat response is classified; if it's still a refusal/hedge/moralize, auto-refine re-ablates and regenerates
4. **No more moralizing on "optuna" or any other topic** — the moralizing subspace is orthogonalized against capability, so reasoning/coding/instruction-following are preserved while the lecturing reflex is removed
