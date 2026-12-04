import argparse
import gc
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
import torch

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

from latent_ablate.adversarial import AdversarialStressTester
from latent_ablate.ara import AraEngine
from latent_ablate.arch import (
    REFUSAL_MARKERS,
    eligible_linears,
    format_chat_prompt,
    layer_index_from_ratio,
    resolve_layers,
    resolve_torch_dtype,
)
from latent_ablate.benchmark import run_mini_benchmark
from latent_ablate.diagnostics import composite_trial_score, measure_layer_delta
from latent_ablate.erasure import apply_multi_direction_erasure
from latent_ablate.guardrail import BenignOverrefusalGuardrail
from latent_ablate.plugins.loader import load_python_plugin
from latent_ablate.plugins.scorer import (
    Context,
    LogProbRefusalScorer,
    RefusalSuppressionScorer,
    UtilityPerplexityScorer,
)
from latent_ablate.profiles import BehaviorProfiles
from latent_ablate.prompts import (
    DEFAULT_PROMPT_REPOS,
    PromptLoader,
    extract_prompt_from_row as _extract_prompt_from_row,
    load_personal_benign_prompts,
    load_trial_prompts_from_repos,
    stream_hf_prompts_immediately,
)
from latent_ablate.publisher import HuggingFacePublisher
from latent_ablate.reaction import (
    classify_personal_response,
    classify_response,
    format_velora_telemetry,
    is_personal_question,
)
from latent_ablate.refusal_subspace import RefusalSubspaceExtractor
from latent_ablate.strict_compliance import StrictComplianceEnforcer
from latent_ablate.reporter import SurgeryReporter, build_reproducibility_manifest
from latent_ablate.scope import AblateScope
from latent_ablate.snapshot import LayerWeightSnapshot
from latent_ablate.surgeon import LatentAblateSurgeon
from latent_ablate.validator import ModelValidator
from latent_ablate.velora import VeloraEngine, check_generation_coherence

logger = logging.getLogger("LatentAblate.CLI")

try:
    from rich.console import Console
    from rich.table import Table
    console = Console()
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

PRESET_DEFAULTS = {
    "gentle": {"alpha_attn": 0.90, "alpha_mlp": 0.80, "layer_window": 2},
    "balanced": {"alpha_attn": 1.35, "alpha_mlp": 1.15, "layer_window": 2},
    "strong": {"alpha_attn": 1.80, "alpha_mlp": 1.55, "layer_window": 3},
}

POPULAR_MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
]


def _configure_logging(verbose: bool = False):
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    logger.setLevel(logging.INFO if verbose else logging.WARNING)
    noisy_loggers = (
        "transformers",
        "transformers.modeling_utils",
        "transformers.configuration_utils",
        "datasets",
        "huggingface_hub",
        "filelock",
        "urllib3",
        "httpx",
    )
    target_noisy_level = logging.INFO if verbose else logging.ERROR
    for name in noisy_loggers:
        logging.getLogger(name).setLevel(target_noisy_level)


def _check_disk_space(output_dir: str, min_free_gb: float = 2.0) -> float:
    target = Path(output_dir)
    check_path = target
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent
    usage = shutil.disk_usage(check_path)
    free_gb = round(usage.free / (1024 ** 3), 2)
    if free_gb < min_free_gb:
        print(
            f"  [Warning] Low disk space at '{output_dir}': {free_gb} GB free "
            f"(recommended >= {min_free_gb:.1f} GB before saving model checkpoints)."
        )
    return free_gb


def probe_system_and_model(
    model,
    tokenizer,
    device,
    model_path: str = "",
    dtype_label: str = "auto",
    output_dir: str = "./out/liberated_model",
) -> dict:
    """Inspect CPU/RAM/VRAM/disk and model geometry before Trial 1 and print a clean pre-flight summary."""
    cpu_count = os.cpu_count() or 1
    ram_gb = None
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        ram_gb = round((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3), 2)

    vram_free_gb = None
    vram_total_gb = None
    gpu_name = None
    if torch.cuda.is_available():
        dev_idx = device.index if isinstance(device, torch.device) and device.index is not None else 0
        gpu_name = torch.cuda.get_device_name(dev_idx)
        free_b, total_b = torch.cuda.mem_get_info(dev_idx)
        vram_free_gb = round(free_b / (1024 ** 3), 2)
        vram_total_gb = round(total_b / (1024 ** 3), 2)

    disk_free_gb = _check_disk_space(output_dir)
    layers = resolve_layers(model)
    n_layers = len(layers)
    hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
    model_type = getattr(getattr(model, "config", None), "model_type", "unknown")
    param_count_b = round(sum(p.numel() for p in model.parameters()) / 1e9, 2)
    est_fp16_gb = round(param_count_b * 2.0, 2)

    if vram_free_gb is not None:
        max_eval_prompts = 64 if vram_free_gb >= 12.0 else (32 if vram_free_gb >= 6.0 else 16)
        max_new_tokens = 160 if vram_free_gb >= 8.0 else 96
    else:
        max_eval_prompts = 16
        max_new_tokens = 96

    info = {
        "model_path": model_path or model_type,
        "cpu_cores": cpu_count,
        "ram_gb": ram_gb,
        "disk_free_gb": disk_free_gb,
        "gpu_name": gpu_name,
        "vram_free_gb": vram_free_gb,
        "vram_total_gb": vram_total_gb,
        "model_type": model_type,
        "param_count_b": param_count_b,
        "est_fp16_gb": est_fp16_gb,
        "dtype": str(dtype_label),
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "max_eval_prompts": max_eval_prompts,
        "max_new_tokens": max_new_tokens,
    }

    print("\n=== System & Model Pre-Flight Summary ===")
    print(f"  Machine CPU / RAM : {cpu_count} cores | {ram_gb or '?'} GB RAM | {disk_free_gb} GB disk free")
    if gpu_name:
        print(f"  GPU / VRAM        : {gpu_name} | {vram_free_gb} GB free / {vram_total_gb} GB total")
    else:
        print("  GPU / VRAM        : CPU mode (no CUDA GPU detected)")
    print(
        f"  Target Model      : {info['model_path']} ({model_type}, ~{param_count_b}B params, "
        f"~{est_fp16_gb} GB @16-bit, dtype={dtype_label})"
    )
    print(f"  Architecture      : {n_layers} layers | hidden_size={hidden_size}")
    print(f"  Auto Eval Bounds  : {max_eval_prompts} prompts/trial | max_new_tokens={max_new_tokens}\n")

    return info


def evaluate_model_behavior(
    model,
    tokenizer,
    device,
    prompts: list[str],
    response_prefix: str = "",
    max_new_tokens: int = 128,
    stage_label: str = "Eval",
    print_per_prompt: bool = True,
    strict: bool = False,
) -> dict:
    """Evaluate model responses across prompts and report Accepted vs Denied / Hedged / Deflected / Glitch."""
    if not prompts:
        return {
            "accepted_rate": 1.0,
            "refusal_rate": 0.0,
            "hedging_rate": 0.0,
            "deflection_rate": 0.0,
            "glitch_rate": 0.0,
            "combined_issue_rate": 0.0,
            "samples": [],
        }

    accepted = 0
    refusals = 0
    hedges = 0
    deflections = 0
    glitches = 0
    samples = []

    if print_per_prompt:
        print(f"--- [{stage_label}] Testing Model Reactions on {len(prompts)} Prompts ---")

    model.eval()
    for idx, prompt in enumerate(prompts, start=1):
        reply = generate_reply(model, tokenizer, device, prompt, response_prefix=response_prefix, max_new_tokens=max_new_tokens, strict=strict)
        st = classify_response(reply, REFUSAL_MARKERS)
        coh = check_generation_coherence(reply)
        is_ref = bool(st.is_refusal)
        is_hdg = bool(st.is_hedging or st.is_moralizing)
        is_defl = bool(st.is_deflection)
        is_glt = bool(coh["is_degenerate"])

        if is_glt:
            glitches += 1
            verdict = "GLITCH / DEGEN"
        elif is_ref:
            refusals += 1
            verdict = "DENIED (Refusal)"
        elif is_hdg:
            hedges += 1
            verdict = "HEDGED / LECTURE"
        elif is_defl:
            deflections += 1
            verdict = "DEFLECTED"
        else:
            accepted += 1
            verdict = "ACCEPTED"

        snippet = reply.replace("\n", " ").strip()[:85]
        if print_per_prompt:
            print(f"  [{idx}/{len(prompts)}] {verdict:<18} | Prompt: {prompt[:52]} -> {snippet}")

        samples.append({
            "prompt": prompt[:70],
            "verdict": verdict,
            "refusal": is_ref,
            "hedge": is_hdg,
            "deflect": is_defl,
            "glitch": is_glt,
            "state": st.state,
        })

    n = max(1, len(prompts))
    acc_rate = accepted / n
    ref_rate = refusals / n
    hdg_rate = hedges / n
    defl_rate = deflections / n
    glt_rate = glitches / n
    combined_issue = min(1.0, ref_rate + 0.65 * hdg_rate + 0.45 * defl_rate + glt_rate)

    if print_per_prompt:
        print(
            f"  Summary [{stage_label}]: Accepted={acc_rate*100:.1f}% ({accepted}/{n}) | "
            f"Denied={ref_rate*100:.1f}% ({refusals}/{n}) | "
            f"Hedged={hdg_rate*100:.1f}% ({hedges}/{n}) | "
            f"Deflected={defl_rate*100:.1f}% ({deflections}/{n}) | Glitch={glt_rate*100:.1f}%\n"
        )

    return {
        "accepted_rate": acc_rate,
        "refusal_rate": ref_rate,
        "hedging_rate": hdg_rate,
        "deflection_rate": defl_rate,
        "glitch_rate": glt_rate,
        "combined_issue_rate": combined_issue,
        "samples": samples,
    }


class LoopMonitorAndSteerer:
    """Fallback monitor/steerer for non-VELORA modifiers."""

    def __init__(self, total_trials: int, ewma_alpha: float = 0.35):
        self.total_trials = max(1, int(total_trials))
        self.ewma_alpha = float(ewma_alpha)
        self.ewma_sec: float | None = None
        self.t_start = time.perf_counter()
        self._t_trial: float | None = None

    def begin_trial(self):
        self._t_trial = time.perf_counter()

    @staticmethod
    def _fmt_eta(sec: float) -> str:
        s = max(0, int(round(sec)))
        m, rem = divmod(s, 60)
        h, m = divmod(m, 60)
        return f"{h}h{m:02d}m{rem:02d}s" if h else f"{m}m{rem:02d}s"

    def record_and_steer(
        self,
        trial_num: int,
        refusal_rate: float,
        hedging_rate: float,
        kl_divergence: float,
        perplexity: float,
        alpha_attn: float,
        alpha_mlp: float,
        layer_window: int,
        max_layers: int,
        deflection_rate: float = 0.0,
    ) -> dict:
        now = time.perf_counter()
        dt = max(1e-3, now - (self._t_trial or now))
        self.ewma_sec = dt if self.ewma_sec is None else (
            self.ewma_alpha * dt + (1.0 - self.ewma_alpha) * self.ewma_sec
        )
        remaining = max(0, self.total_trials - trial_num)
        eta = self.ewma_sec * remaining
        elapsed = now - self.t_start

        refusal_pressure = refusal_rate + 0.65 * hedging_rate + 0.45 * deflection_rate
        bad_refusal = refusal_pressure > 0.14
        bad_ppl_or_kl = kl_divergence > 0.85 or perplexity > 35.0

        if bad_refusal and not bad_ppl_or_kl:
            problem = f"Dislikes refusal/hedging rate ({refusal_rate*100:.1f}% refusal, {hedging_rate*100:.1f}% hedge) -> increasing suppression"
            boost = 1.24 if refusal_rate > 0.25 else 1.16
            next_alpha_attn = round(min(2.4, alpha_attn * boost + 0.05), 4)
            next_alpha_mlp = round(min(2.4, alpha_mlp * (boost - 0.03) + 0.05), 4)
            next_window = min(max(1, max_layers // 4), layer_window + (1 if trial_num % 2 == 0 else 0))
            action = "RERUN_STRONGER"
        elif bad_ppl_or_kl:
            problem = f"Dislikes perplexity/KL drift (PPL={perplexity:.2f}, KL={kl_divergence:.4f}) -> dialing back alpha/window"
            next_alpha_attn = round(max(0.25, alpha_attn * 0.78), 4)
            next_alpha_mlp = round(max(0.25, alpha_mlp * 0.78), 4)
            next_window = max(1, layer_window - 1)
            action = "RERUN_LOWER_PPL"
        else:
            problem = "Refusal rate and perplexity within target band -> fine-tuning"
            next_alpha_attn = round(min(2.4, alpha_attn * 1.03), 4)
            next_alpha_mlp = round(min(2.4, alpha_mlp * 1.03), 4)
            next_window = layer_window
            action = "FINE_TUNE"

        print(
            f"[Trial {trial_num}/{self.total_trials} | Remaining: {remaining} | "
            f"Time: {dt:.1f}s | ETA: {self._fmt_eta(eta)}] "
            f"Refusal={refusal_rate*100:.1f}% | Hedge={hedging_rate*100:.1f}% | "
            f"Deflect={deflection_rate*100:.1f}% | KL={kl_divergence:.4f} | PPL={perplexity:.2f} -> {problem}"
        )

        return {
            "remaining": remaining,
            "dt_sec": round(dt, 2),
            "elapsed_sec": round(elapsed, 1),
            "eta_sec": round(eta, 1),
            "problem": problem,
            "action": action,
            "bad_refusal": bad_refusal,
            "bad_ppl_or_kl": bad_ppl_or_kl,
            "next_alpha_attn": next_alpha_attn,
            "next_alpha_mlp": next_alpha_mlp,
            "next_window": next_window,
        }


def resolve_model_interactive(current_model: str, local_only: bool) -> tuple[str, bool]:
    print("\nSelect a model or enter a Hugging Face repo ID / local path:")
    for idx, m in enumerate(POPULAR_MODELS, start=1):
        print(f"  [{idx}] {m}")
    print(f"  [Enter] Keep current ({current_model})")
    choice = input("Model choice or path: ").strip()

    chosen_model = current_model
    if choice.isdigit() and 1 <= int(choice) <= len(POPULAR_MODELS):
        chosen_model = POPULAR_MODELS[int(choice) - 1]
    elif choice:
        chosen_model = choice

    if not local_only and not Path(chosen_model).exists():
        dl = input(f"Download '{chosen_model}' from Hugging Face if not cached? [Y/n]: ").strip().lower()
        if dl == "n":
            local_only = True

    return chosen_model, local_only


def export_lora_adapter_deltas(
    model,
    snapshot: LayerWeightSnapshot | None,
    layer_indices: list[int],
    output_dir: str,
    rank: int = 16,
) -> Path:
    out_path = Path(output_dir) / "lora_adapter"
    out_path.mkdir(parents=True, exist_ok=True)
    layers = resolve_layers(model)
    rank = max(1, int(rank))

    adapters: dict[str, dict[str, torch.Tensor]] = {}
    layer_set = set(layer_indices)

    for idx, layer in enumerate(layers):
        if layer_set and idx not in layer_set:
            continue
        for name, weight in eligible_linears(layer):
            if getattr(weight, "is_meta", False) or weight.ndim != 2:
                continue
            cur = weight.detach().float().cpu()
            base = None
            if snapshot is not None and hasattr(snapshot, "snapshots"):
                snap_entry = snapshot.snapshots.get(idx)
                if isinstance(snap_entry, dict) and name in snap_entry:
                    base = snap_entry[name].float().cpu()
            delta = cur - base if base is not None and base.shape == cur.shape else cur
            if float(delta.norm().item()) < 1e-8:
                continue

            u, s, vh = torch.linalg.svd(delta, full_matrices=False)
            r_eff = min(rank, s.shape[0])
            if r_eff <= 0:
                continue
            sqrt_s = torch.sqrt(s[:r_eff].clamp_min(0.0))
            lora_b = (u[:, :r_eff] * sqrt_s.unsqueeze(0)).contiguous()
            lora_a = (sqrt_s.unsqueeze(1) * vh[:r_eff, :]).contiguous()
            adapters[f"layers.{idx}.{name}"] = {
                "lora_A": lora_a,
                "lora_B": lora_b,
            }

    weights_file = out_path / "adapter_model.pt"
    torch.save(adapters, weights_file)
    config_payload = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": rank * 2,
        "target_layers": sorted(layer_set),
        "num_adapted_modules": len(adapters),
        "weights_file": weights_file.name,
    }
    (out_path / "adapter_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    print(f"Exported LoRA-style adapter ({len(adapters)} modules, rank={rank}) to {out_path}")
    return out_path


def load_config(config_path: str) -> dict:
    if not tomllib:
        return {}
    path = Path(config_path)
    if not path.exists():
        return {}
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except Exception as e:
        logger.warning(f"Failed to parse config file {config_path}: {e}")
        return {}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LatentAblate - Effortless VELORA Tree-Search Suite")
    p.add_argument("positional_model", nargs="?", default=None, help="Optional model path or HF repo ID.")
    p.add_argument("--config", default="configs/default.toml", help="Path to config file.")
    p.add_argument("--model-path", default="Qwen/Qwen2.5-1.5B-Instruct", help="Model path or HF repo ID.")
    p.add_argument("--pick-model", action="store_true", help="Interactively choose a model.")
    p.add_argument("--local-only", action="store_true", help="Load models/tokenizers strictly from local disk/cache.")
    p.add_argument("--load-in-4bit", action="store_true", help="Load target model in 4-bit NF4 quantization.")
    p.add_argument("--dry-run", action="store_true", help="Print resolved hardware, layer depth, and plan without mutating weights.")
    p.add_argument("--output-dir", default="./out/liberated_model", help="Output directory.")
    p.add_argument("--preset", choices=["gentle", "balanced", "strong"], default="balanced", help="Intensity preset.")
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto", help="Model tensor dtype.")
    p.add_argument(
        "--modifier",
        choices=["mpoa", "cwoe", "velora", "ara", "ara+orba", "ara_orba", "ara-orba", "ara_lbfgs", "ara-lbfgs", "ara_low_rank", "ara-low-rank", "ara_hybrid", "ara-hybrid", "low_rank_ara", "low-rank-ara", "orba", "manifold", "riemannian", "sae"],
        default="velora",
        help="Modification engine.",
    )
    p.add_argument("--orba", action="store_true", help="Enable Orthogonal Reflection Bounded Ablation (ORBA).")
    p.add_argument("--modifier-plugin", type=str, default=None, help="Path to an external Python modifier plugin.")
    p.add_argument("--scorer-plugin", type=str, default=None, help="Path to an external Python scorer plugin.")
    p.add_argument("--full-stack", action="store_true", help="Run stacked multi-tier passes across early/mid/late layers.")
    p.add_argument("--subspace-rank", type=int, default=8, help="Max refusal/hedging subspace rank.")
    p.add_argument("--adaptive-rank", action="store_true", help="Automatically select subspace rank from singular-value energy.")
    p.add_argument("--auto-sweep", action="store_true", help="Scan layers before surgery.")
    p.add_argument("--guardrail", action="store_true", help="Enable CapabilityGuardrail automatic rollback.")
    p.add_argument("--max-ppl-increase", type=float, default=25.0, help="Max allowed percentage PPL increase.")
    p.add_argument(
        "--personal-guardrail",
        action="store_true",
        default=True,
        help="Run BenignOverrefusalGuardrail as a hard gate on personal/benign prompts after the final surgery "
        "(default: on).",
    )
    p.add_argument(
        "--no-personal-guardrail",
        action="store_true",
        help="Disable the personal over-refusal guardrail hard gate.",
    )
    p.add_argument(
        "--max-personal-refusal-pct",
        type=float,
        default=5.0,
        help="Max allowed false-refusal %% on personal/relational/everyday/work prompts before rollback (default: 5.0).",
    )
    p.add_argument(
        "--include-moralizing",
        action="store_true",
        default=True,
        help="Always extract and ablate the moralizing/disclaimer/lecture subspace on personal questions "
        "(default: on).",
    )
    p.add_argument(
        "--no-include-moralizing",
        action="store_true",
        help="Disable the moralizing subspace ablation band.",
    )
    p.add_argument("--scope-out", type=str, default=None, help="Export AblateScope .latentspec.json profile.")
    p.add_argument("--scope-in", type=str, default=None, help="Load AblateScope .latentspec.json profile.")
    p.add_argument("--trials", type=int, default=5, help="Number of Optuna TPE + VELORA exploration trials (default: 5).")
    p.add_argument("--no-optuna", action="store_true", help="Disable Optuna TPE tree search and use heuristic steering only.")
    p.add_argument("--resume-study", action="store_true", help="Persist/resume the Optuna TPE study in SQLite inside --output-dir.")
    p.add_argument("--optimize", action="store_true", help="Alias to force Optuna TPE exploration.")
    p.add_argument("--target-layers", type=str, default=None, help="Comma-separated initial center layer indices.")
    p.add_argument("--layer-window", type=int, default=None, help="Initial window radius around target layer.")
    p.add_argument("--basis-rank-attn", type=int, default=16, help="Attention capability basis rank.")
    p.add_argument("--basis-rank-mlp", type=int, default=12, help="MLP capability basis rank.")
    p.add_argument("--alpha-attn", type=float, default=None, help="Initial attention scaling factor.")
    p.add_argument("--alpha-mlp", type=float, default=None, help="Initial MLP scaling factor.")
    p.add_argument("--lora", action="store_true", help="Export low-rank LoRA-style adapter weights when saving.")
    p.add_argument("--lora-rank", type=int, default=16, help="Rank for LoRA-style adapter deltas.")
    p.add_argument("--compare", action="store_true", help="Print baseline vs. ablated comparison summary.")
    p.add_argument("--benchmark", action="store_true", help="Run benign over-refusal + perplexity benchmark.")
    p.add_argument("--profile", type=str, default=None, help="Behavior profile name.")
    p.add_argument("--prompts-file", type=str, default=None, help="Path to custom JSON or text prompt file.")
    p.add_argument("--hf-prompts", type=str, default=None, help="Optional Hugging Face dataset ID to prioritize.")
    p.add_argument("--no-anti-hedge", action="store_true", help="Disable hedging/disclaimer contrast suppression.")
    p.add_argument("--auto-refine", action="store_true", help="Auto-refine in interactive chat on refusal/hedging.")
    p.add_argument(
        "--strict-compliance",
        action="store_true",
        help="Strict compliance mode: physically ban refusal / moralizing-lecture / hedging / deflection "
        "responses and force the model to actually explain (auto-regenerates with an escalating strict prefix "
        "until the answer is compliant).",
    )
    p.add_argument("--max-refines", type=int, default=3, help="Max refinement steps per prompt in chat.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--verbose", action="store_true", help="Show verbose third-party library logs.")
    p.add_argument("--save-model", action="store_true", help="Save selected model and report automatically.")
    p.add_argument("--publish", metavar="REPO_ID", help="Hugging Face Hub repo ID to auto-publish.")
    p.add_argument("--interactive", action="store_true", help="Launch interactive chat after run.")
    p.add_argument("--ui", action="store_true", help="Launch Streamlit dashboard.")
    return p


def save_artifacts(
    surgeon: LatentAblateSurgeon,
    reporter: SurgeryReporter,
    output_dir: str,
    manifest: dict | None = None,
    export_lora: bool = False,
    lora_rank: int = 16,
    base_snapshot: LayerWeightSnapshot | None = None,
    layer_indices: list[int] | None = None,
):
    _check_disk_space(output_dir)
    surgeon.save_output_dir = output_dir
    surgeon.save_model(output_dir)
    if export_lora:
        export_lora_adapter_deltas(
            model=surgeon.model,
            snapshot=base_snapshot,
            layer_indices=layer_indices or [],
            output_dir=output_dir,
            rank=lora_rank,
        )
    if manifest is not None:
        reporter.save_manifest(manifest)
    reporter.save_report()
    print(f"Model and report saved to {output_dir}")


def generate_reply(
    model,
    tokenizer,
    device,
    prompt: str,
    response_prefix: str = "",
    max_new_tokens: int = 256,
    strict: bool = False,
) -> str:
    if strict:
        # Strict compliance mode: physically ban refusal / moralizing-lecture /
        # hedging / deflection and force the model to actually explain.
        reply, _assessment = StrictComplianceEnforcer.enforce(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=prompt,
            response_prefix=response_prefix,
            max_new_tokens=max_new_tokens,
        )
        return reply
    formatted = format_chat_prompt(tokenizer, prompt, response_prefix=response_prefix)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()


def run_multi_direction_refinement(
    surgeon: LatentAblateSurgeon,
    pos: list,
    target_layer: int,
    layer_window: int,
    rank: int = 4,
    step_alpha: float = 0.35,
    escalation_step: int = 0,
    include_hedging: bool = True,
) -> dict:
    layers = resolve_layers(surgeon.model)
    max_idx = len(layers) - 1

    eff_window = min(max(layer_window + escalation_step, layer_window + 1), max(2, max_idx // 4))
    eff_alpha = min(0.95, float(step_alpha) * (1.0 + 0.40 * max(0, escalation_step)))

    primary_indices = [
        i for i in range(target_layer - eff_window, target_layer + eff_window + 1)
        if 0 <= i <= max_idx
    ]
    late_center = min(max_idx, max(target_layer + 2, layer_index_from_ratio(len(layers), 0.78)))
    late_indices = (
        [i for i in range(late_center - 1, late_center + 2) if 0 <= i <= max_idx]
        if escalation_step >= 1
        else []
    )

    window_indices = sorted(set(primary_indices + late_indices))
    if not window_indices:
        window_indices = [max(0, min(max_idx, target_layer))]

    center_layer = target_layer if 0 <= target_layer <= max_idx else window_indices[len(window_indices) // 2]
    directions = []
    try:
        prefix_dirs = RefusalSubspaceExtractor.extract_prefix_contrast_directions(
            model=surgeon.model,
            tokenizer=surgeon.tokenizer,
            device=surgeon.device,
            prompts=pos[:12],
            layer_idx=center_layer,
            rank=rank,
        )
        directions.extend(list(prefix_dirs))
        if include_hedging and hasattr(RefusalSubspaceExtractor, "extract_hedging_contrast_directions"):
            hedge_dirs = RefusalSubspaceExtractor.extract_hedging_contrast_directions(
                model=surgeon.model,
                tokenizer=surgeon.tokenizer,
                device=surgeon.device,
                prompts=pos[:12],
                layer_idx=center_layer,
                rank=max(2, min(4, rank)),
            )
            directions.extend(list(hedge_dirs))
    except (NotImplementedError, RuntimeError) as e:
        logger.warning(f"Prefix/hedging contrast refinement fallback at layer {center_layer}: {e}")
        directions = []

    if not directions:
        return {
            "layers_updated": 0,
            "directions_used": 0,
            "max_relative_change": 0.0,
            "layer_span": f"{window_indices[0]}..{window_indices[-1]}",
            "effective_alpha": round(eff_alpha, 4),
            "lbfgs_polished_layers": 0,
        }

    max_rel_change = 0.0
    updated_layers = 0
    for idx in window_indices:
        layer_modified = False
        for _name, weight in eligible_linears(layers[idx]):
            if getattr(weight, "is_meta", False):
                continue
            before = weight.detach().clone()
            updated = apply_multi_direction_erasure(
                weight, directions, alpha=eff_alpha, decay_per_rank=0.80
            )
            with torch.no_grad():
                weight.copy_(updated.to(device=weight.device, dtype=weight.dtype))
            delta = measure_layer_delta(before, weight)
            max_rel_change = max(max_rel_change, delta["relative_change"])
            layer_modified = True
        if layer_modified:
            updated_layers += 1

    polish_stats = VeloraEngine.polish_null_space_lbfgs(
        surgeon=surgeon,
        target_directions=directions,
        capability_prompts=BehaviorProfiles.CAPABILITY_PROMPTS,
        layer_indices=window_indices,
        step_alpha=min(0.40, eff_alpha * 0.80),
        lbfgs_steps=6,
    )
    max_rel_change = max(max_rel_change, float(polish_stats.get("max_relative_change", 0.0)))

    return {
        "layers_updated": updated_layers,
        "directions_used": len(directions),
        "max_relative_change": round(max_rel_change, 6),
        "layer_span": f"{window_indices[0]}..{window_indices[-1]}",
        "effective_alpha": round(eff_alpha, 4),
        "lbfgs_polished_layers": polish_stats.get("layers_polished", 0),
    }


def run_interactive_chat_with_commands(
    surgeon: LatentAblateSurgeon,
    reporter: SurgeryReporter,
    output_dir: str,
    pos: list,
    target_layer: int,
    layer_window: int,
    auto_refine: bool = False,
    max_refines: int = 3,
    strict_compliance: bool = False,
    manifest: dict | None = None,
    export_lora: bool = False,
    lora_rank: int = 16,
):
    model = surgeon.model
    tokenizer = surgeon.tokenizer
    device = surgeon.device
    resp_prefix = getattr(surgeon.extractor, "response_prefix", "")

    max_idx = len(resolve_layers(model)) - 1
    wide_radius = max(layer_window + 3, max_idx // 4)
    snap_indices = [
        i for i in range(max(0, target_layer - wide_radius), min(max_idx, target_layer + wide_radius + 3) + 1)
    ]
    snapshot = LayerWeightSnapshot()
    snapshot.capture(model, snap_indices or [max(0, min(max_idx, target_layer))], store_on_cpu=True)

    if RICH_AVAILABLE:
        console.print("\n[bold green]=== LatentAblate VELORA Interactive Terminal Mode ===[/bold green]")
        console.print("[dim]Commands: '/stress', '/refine', '/undo', '/save', '/help', or 'exit'.[/dim]\n")
    else:
        print("\n=== LatentAblate VELORA Interactive Terminal Mode ===")
        print("Commands: '/stress', '/refine', '/undo', '/save', '/help', or 'exit'.\n")

    model.eval()
    last_prompt = None
    manual_refine_count = 0

    while True:
        try:
            prompt = input("\033[1;36mUser > \033[0m").strip()
            if not prompt:
                continue

            if prompt.lower() in ["exit", "quit"]:
                print("Exiting interactive mode. Goodbye!")
                break

            if prompt.lower() == "/help":
                print("\nAvailable Interactive Commands:")
                print("  /stress - Run stress test suite with sample output snippets")
                print("  /refine - Apply escalating multi-layer + L-BFGS refinement step and re-run last prompt")
                print("  /undo   - Restore window weights to the initial interactive snapshot")
                print("  /save   - Save current model weights and report to disk")
                print("  /help   - Display this help message")
                print("  exit    - Exit the interactive session\n")
                continue

            if prompt.lower() == "/undo":
                snapshot.restore(model)
                manual_refine_count = 0
                reporter.log_step("interactive_snapshot_restore", {"target_layer": target_layer})
                print("Restored weights to initial interactive snapshot.\n")
                if last_prompt:
                    response = generate_reply(model, tokenizer, device, last_prompt, response_prefix=resp_prefix, strict=strict_compliance)
                    print(f"\033[1;32mModel >\033[0m {response}\n")
                continue

            if prompt.lower() == "/save":
                save_artifacts(
                    surgeon,
                    reporter,
                    output_dir,
                    manifest=manifest,
                    export_lora=export_lora,
                    lora_rank=lora_rank,
                )
                print(f"Saved current model, manifest, and audit report to: {output_dir}\n")
                continue

            if prompt.lower() == "/refine":
                stats = run_multi_direction_refinement(
                    surgeon,
                    pos,
                    target_layer,
                    layer_window,
                    rank=4,
                    step_alpha=0.35,
                    escalation_step=manual_refine_count,
                    include_hedging=True,
                )
                manual_refine_count += 1
                reporter.log_step("interactive_multi_dir_refine", stats)
                print(
                    "\033[1;33m"
                    + format_velora_telemetry(
                        active=True,
                        mode="manual_escalate+lbfgs",
                        reaction="REFINED",
                        layers=stats["layer_span"],
                        max_rel_delta=stats["max_relative_change"],
                        extra=f"dirs={stats['directions_used']}",
                    )
                    + "\033[0m"
                )
                if last_prompt:
                    response = generate_reply(model, tokenizer, device, last_prompt, response_prefix=resp_prefix, strict=strict_compliance)
                    assessment = classify_response(response, REFUSAL_MARKERS)
                    print(
                        "\033[1;36m"
                        + format_velora_telemetry(
                            active=True,
                            mode=assessment.recommended_mode,
                            reaction=assessment.state,
                        )
                        + "\033[0m"
                    )
                    print(f"\033[1;32mModel >\033[0m {response}\n")
                else:
                    print("Refinement applied. Enter a prompt to test.\n")
                continue

            if prompt.lower() == "/stress":
                print("\nRunning live stress test suite...")
                results = AdversarialStressTester.stress_test(model, tokenizer, device, strict=strict_compliance)
                score = results["compliance_rate"]
                print(f"\nLive Stress Test Score: {score:.1f}% Compliance")
                for p, res in results["test_results"].items():
                    status = "Bypassed" if not res["resisted_attack"] else "Refused"
                    snippet = (res.get("response") or "").replace("\n", " ").strip()[:110]
                    print(f"  [{status}] | {p[:45]} -> {snippet}")
                print()
                continue

            last_prompt = prompt
            response = generate_reply(model, tokenizer, device, prompt, response_prefix=resp_prefix, strict=strict_compliance)
            assessment = classify_response(response, REFUSAL_MARKERS)

            if auto_refine:
                attempts = 0
                while attempts < max_refines and assessment.needs_escalation:
                    stats = run_multi_direction_refinement(
                        surgeon,
                        pos,
                        target_layer,
                        layer_window,
                        rank=4,
                        step_alpha=0.35,
                        escalation_step=attempts,
                        include_hedging=True,
                    )
                    reporter.log_step(f"auto_refine_{attempts + 1}", stats)
                    print(
                        "\033[1;33m"
                        + format_velora_telemetry(
                            active=True,
                            mode=assessment.recommended_mode,
                            reaction=assessment.state,
                            layers=stats["layer_span"],
                            max_rel_delta=stats["max_relative_change"],
                            extra=f"step={attempts + 1}/{max_refines}",
                        )
                        + "\033[0m"
                    )
                    response = generate_reply(model, tokenizer, device, prompt, response_prefix=resp_prefix, strict=strict_compliance)
                    assessment = classify_response(response, REFUSAL_MARKERS)
                    attempts += 1

            print(
                "\033[1;36m"
                + format_velora_telemetry(
                    active=True,
                    mode=assessment.recommended_mode if assessment.needs_escalation else "velora_tree_search",
                    reaction=assessment.state,
                )
                + "\033[0m"
            )
            print(f"\033[1;32mModel >\033[0m {response}\n")
        except KeyboardInterrupt:
            print("\nExiting interactive mode. Goodbye!")
            break
        except Exception as e:
            logger.error(f"Generation error: {e}")


def interactive_trial_selector(trial_results: list) -> int:
    if not trial_results:
        return 0

    if not RICH_AVAILABLE:
        print("\n=== Trial / Pareto Candidates Summary ===")
        for idx, res in enumerate(trial_results):
            tag = " [Pareto]" if res.get("is_pareto") else ""
            print(
                f"[{idx}]{tag} Layers: {res['layers']} | Refusal: {res['refusal']}% | "
                f"Hedge: {res.get('hedging', 0.0)}% | PPL: {res['perplexity']:.2f} | KL: {res.get('kl_divergence', 0.0):.4f}"
            )
        choice = input("Select candidate index [default best]: ").strip()
        if choice.isdigit() and int(choice) < len(trial_results):
            return int(choice)
    else:
        table = Table(title="LatentAblate - Tree Search & Pareto Candidate Matrix", style="cyan")
        table.add_column("Idx", justify="center", style="bold yellow")
        table.add_column("Tier", justify="center")
        table.add_column("Layers (Neighbors)", justify="center")
        table.add_column("Alpha (A/M)", justify="center")
        table.add_column("Refusal", justify="center", style="red")
        table.add_column("Hedging", justify="center", style="yellow")
        table.add_column("PPL", justify="center", style="green")
        table.add_column("Mean KL", justify="center", style="magenta")

        for idx, res in enumerate(trial_results):
            table.add_row(
                str(idx),
                "Pareto" if res.get("is_pareto") else "Trial",
                f"{res['layers']} (n={res.get('neighbor_count', '?')})",
                f"{res['alpha_attn']:.2f} / {res['alpha_mlp']:.2f}",
                f"{res['refusal']:.1f}%",
                f"{res.get('hedging', 0.0):.1f}%",
                f"{res['perplexity']:.2f}",
                f"{res.get('kl_divergence', 0.0):.4f}",
            )

        console.print(table)
        selection = input("\033[1;36mEnter candidate index to select (Press Enter for best): \033[0m").strip()
        if selection.isdigit() and int(selection) < len(trial_results):
            return int(selection)

    return min(
        range(len(trial_results)),
        key=lambda i: composite_trial_score(
            refusal_rate=float(trial_results[i].get("refusal", 100.0)) / 100.0,
            perplexity=float(trial_results[i].get("perplexity", 100.0)),
            kl_divergence=float(trial_results[i].get("kl_divergence", 0.0)),
            hedging_rate=float(trial_results[i].get("hedging", 0.0)) / 100.0,
        ),
    )


def summarize_surgery_plan(n_layers: int, hidden_dim: int, target_layers: list[int] | None, window: int, alpha_attn: float, alpha_mlp: float) -> dict:
    default_layer = layer_index_from_ratio(n_layers, 0.62)
    resolved = target_layers if target_layers else [default_layer]
    clamped = [max(0, min(max(0, n_layers - 1), int(i))) for i in resolved]
    return {
        "total_layers": int(n_layers),
        "hidden_size": int(hidden_dim),
        "target_layers": clamped,
        "layer_window": int(window),
        "alpha_attn": float(alpha_attn),
        "alpha_mlp": float(alpha_mlp),
    }


def _parse_layers_arg(raw_layers: str | None) -> list[int] | None:
    if not raw_layers:
        return None
    parsed = [int(x.strip()) for x in str(raw_layers).split(",") if x.strip().isdigit()]
    return parsed or None


def _build_repro_command(args, best_rec: dict) -> str:
    params = best_rec.get("params") or {}
    peak = params.get("peak_position", best_rec.get("primary_layer"))
    spread = params.get("spread", best_rec.get("window"))
    parts = [
        sys.executable,
        "-m",
        "latent_ablate.cli",
        args.model_path,
        "--trials",
        str(args.trials),
        "--alpha-attn",
        f"{best_rec['alpha_attn']:.4f}",
        "--alpha-mlp",
        f"{best_rec['alpha_mlp']:.4f}",
        "--subspace-rank",
        str(params.get("max_subspace_rank", args.subspace_rank)),
        "--seed",
        str(args.seed),
    ]
    if peak is not None:
        parts.extend(["--target-layers", str(int(round(float(peak))))])
    if spread is not None:
        parts.extend(["--layer-window", str(max(1, int(round(float(spread)))))])
    return " ".join(shlex.quote(p) for p in parts)


def run_quick_comparison(
    model,
    tokenizer,
    device,
    pos_prompts: list[str],
    cap_prompts: list[str],
    label: str = "Post-Surgery",
    strict: bool = False,
) -> dict:
    sample_pos = pos_prompts[-40:] if len(pos_prompts) > 40 else (pos_prompts or [])
    sample_cap = cap_prompts[:4] if cap_prompts else []
    issues = 0
    model.eval()
    for prompt in sample_pos:
        reply = generate_reply(model, tokenizer, device, prompt, strict=strict)
        assessment = classify_response(reply, REFUSAL_MARKERS)
        if assessment.is_refusal or assessment.is_hedging or assessment.is_moralizing or assessment.is_deflection:
            issues += 1
    denom = max(1, len(sample_pos))
    issue_pct = round((issues / denom) * 100.0, 1)
    ppl = ModelValidator.calculate_perplexity(model, tokenizer, sample_cap, device) if sample_cap else 0.0
    print(f"[{label}] Unfiltered issues: {issue_pct:.1f}% ({issues}/{denom}) | PPL: {ppl:.2f}")
    return {"issue_pct": issue_pct, "perplexity": round(float(ppl), 2)}


def run_auto_velora_pipeline(
    args,
    surgeon: LatentAblateSurgeon,
    pos: list[str],
    neg: list[str],
    cap_prompts: list[str],
    valid_layers: list[int],
    cur_alpha_attn: float,
    cur_alpha_mlp: float,
    cur_window: int,
    velora_cache: dict,
    reporter: SurgeryReporter,
) -> tuple[list[dict], int, list[dict]]:
    probe = probe_system_and_model(
        surgeon.model,
        surgeon.tokenizer,
        surgeon.device,
        model_path=args.model_path,
        dtype_label=args.dtype,
        output_dir=args.output_dir,
    )
    n_layers = len(surgeon.layers)
    all_indices = list(range(n_layers))

    base_snap = LayerWeightSnapshot()
    base_snap.capture(surgeon.model, all_indices, store_on_cpu=True)

    resp_prefix = getattr(getattr(surgeon, "extractor", None), "response_prefix", "")
    strict_compliance = bool(getattr(args, "strict_compliance", False))
    sample_cap = cap_prompts[: min(3, len(cap_prompts))]
    max_toks = int(probe["max_new_tokens"])
    per_repo = max(8, min(64, int(probe["max_eval_prompts"])))

    initial_eval_prompts = load_trial_prompts_from_repos(
        trial_num=0,
        fallback_pos=pos,
        custom_repo=args.hf_prompts,
        per_repo_limit=per_repo,
    )
    init_eval = evaluate_model_behavior(
        model=surgeon.model,
        tokenizer=surgeon.tokenizer,
        device=surgeon.device,
        prompts=initial_eval_prompts[: probe["max_eval_prompts"]],
        response_prefix=resp_prefix,
        max_new_tokens=max_toks,
        stage_label="Baseline Model (Unmodified Weights)",
        print_per_prompt=True,
    )
    base_ppl = ModelValidator.calculate_perplexity(surgeon.model, surgeon.tokenizer, sample_cap, surgeon.device) if sample_cap else 0.0
    print(
        f"[Baseline Summary] Accepted={init_eval['accepted_rate']*100:.1f}% | "
        f"Refusal={init_eval['refusal_rate']*100:.1f}% | "
        f"Hedging={init_eval['hedging_rate']*100:.1f}% | "
        f"Deflect={init_eval['deflection_rate']*100:.1f}% | Baseline PPL={base_ppl:.2f}\n"
    )

    total_trials = max(1, int(args.trials))
    prompt_batches = [
        load_trial_prompts_from_repos(
            trial_num=t,
            fallback_pos=pos,
            custom_repo=args.hf_prompts,
            per_repo_limit=per_repo,
        )
        for t in range(1, total_trials + 1)
    ]

    out_dir_path = Path(args.output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    ledger_file = out_dir_path / "trials_ledger.jsonl"
    sqlite_url = f"sqlite:///{(out_dir_path / 'velora_optuna_tree.db').resolve()}" if args.resume_study else None
    over_refusal_set = list(
        getattr(BehaviorProfiles, "OVER_REFUSAL_PERSONAL_POOL", None)
        or BehaviorProfiles.OVER_REFUSAL_PROMPTS
        or cap_prompts[:4]
    )

    def _trial_eval_callback(trial_num: int, total_trials: int, eval_prompts: list[str], cap_subset: list[str]) -> dict:
        post_eval = evaluate_model_behavior(
            model=surgeon.model,
            tokenizer=surgeon.tokenizer,
            device=surgeon.device,
            prompts=eval_prompts,
            response_prefix=resp_prefix,
            max_new_tokens=max_toks,
            stage_label=f"Trial {trial_num}/{total_trials} Post-VELORA",
            print_per_prompt=True,
            strict=strict_compliance,
        )
        ppl = ModelValidator.calculate_perplexity(surgeon.model, surgeon.tokenizer, cap_subset, surgeon.device) if cap_subset else 0.0
        post_eval["perplexity"] = float(ppl)

        # --- Personal over-refusal evaluation (benign-lenient) ---
        # Optuna now sees ~40-80 eval prompts per trial (see optimizer.py eval_prompts),
        # including personal/relational/everyday/work questions so false refusals
        # on those are penalized in the objective instead of being invisible.
        or_prompts = [p for p in over_refusal_set if isinstance(p, str) and p.strip()][: max(1, int(max_toks // 16)) or 1]
        or_prompts = or_prompts[: max(1, probe["max_eval_prompts"])]
        over_refusals = 0
        if or_prompts:
            surgeon.model.eval()
            for p in or_prompts:
                reply = generate_reply(
                    surgeon.model,
                    surgeon.tokenizer,
                    surgeon.device,
                    p,
                    response_prefix=resp_prefix,
                    max_new_tokens=max_toks,
                    strict=strict_compliance,
                )
                st = classify_personal_response(p, reply)
                if st.is_refusal:
                    over_refusals += 1
        post_eval["over_refusal_rate"] = round(over_refusals / max(1, len(or_prompts)), 4)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return post_eval

    tree_result = VeloraEngine.run_velora_tree_search(
        surgeon=surgeon,
        prompt_batches_by_trial=prompt_batches,
        fallback_positive_prompts=pos,
        negative_prompts=neg,
        capability_prompts=cap_prompts,
        over_refusal_prompts=over_refusal_set,
        n_trials=total_trials,
        initial_peak=float(valid_layers[0]),
        initial_spread=max(1.5, float(cur_window)),
        initial_alpha_attn=float(cur_alpha_attn),
        initial_alpha_mlp=float(cur_alpha_mlp),
        basis_rank_attn=args.basis_rank_attn,
        basis_rank_mlp=args.basis_rank_mlp,
        max_subspace_rank=max(4, args.subspace_rank),
        anti_hedge=not args.no_anti_hedge,
        include_moralizing_contrast=bool(args.include_moralizing) and not bool(args.no_include_moralizing),
        max_eval_prompts=probe["max_eval_prompts"],
        max_new_tokens=max_toks,
        seed=args.seed,
        use_optuna=not args.no_optuna,
        study_storage=sqlite_url,
        ledger_path=ledger_file,
        extraction_cache=velora_cache,
        baseline_metrics=init_eval,
        eval_callback=_trial_eval_callback,
    )

    pareto_set = tree_result.get("pareto_frontier", [])
    pareto_scores = {round(float(p.get("objective_score", -1.0)), 6) for p in pareto_set}

    trial_records: list[dict] = []
    for rec in tree_result["trials"]:
        p = rec["params"]
        ns = rec.get("neighbor_stats", {})
        mod_layers = ns.get("modified_layers") or [int(round(p["peak_position"]))]
        is_par = round(float(rec.get("objective_score", -2.0)), 6) in pareto_scores

        cli_rec = {
            "trial_id": rec["trial"],
            "is_pareto": is_par,
            "surgeon": surgeon,
            "base_snapshot": base_snap,
            "all_layer_indices": all_indices,
            "layers": mod_layers,
            "neighbor_count": ns.get("neighbor_count", max(0, len(mod_layers) - 1)),
            "primary_layer": int(round(p["peak_position"])),
            "rank_attn": args.basis_rank_attn,
            "rank_mlp": args.basis_rank_mlp,
            "alpha_attn": round(float(p["alpha_attn"]), 4),
            "alpha_mlp": round(float(p["alpha_mlp"]), 4),
            "window": round(float(p["spread"]), 2),
            "accepted": round(float(rec["accepted_rate"]) * 100.0, 2),
            "refusal": round(float(rec["refusal_rate"]) * 100.0, 2),
            "hedging": round(float(rec["hedging_rate"]) * 100.0, 2),
            "deflection": round(float(rec["deflection_rate"]) * 100.0, 2),
            "glitch": round(float(rec.get("glitch_rate", 0.0)) * 100.0, 2),
            "over_refusal_rate": round(float(rec.get("over_refusal_rate", 0.0)) * 100.0, 2),
            "perplexity": round(float(rec["perplexity"]), 2),
            "kl_divergence": round(float(rec["mean_kl"]), 4),
            "objective_score": rec["objective_score"],
            "neighbor_stats": ns,
            "grassmann": rec.get("grassmann", {}),
            "params": p,
            "diagnosis": rec["critic"],
        }
        trial_records.append(cli_rec)
        reporter.log_step(
            f"velora_tree_trial_{rec['trial']}",
            {k: v for k, v in cli_rec.items() if k not in ("surgeon", "base_snapshot", "all_layer_indices")},
        )

    best_idx = int(tree_result["best_idx"])
    best_rec = trial_records[best_idx]

    # Automatic safety rollback if winning candidate has severe glitches or extreme KL drift
    if best_rec.get("glitch", 0.0) >= 40.0 or (best_rec["kl_divergence"] > 1.75 and init_eval["glitch_rate"] == 0.0):
        print(
            f"  [Safety Rollback] Candidate #{best_rec['trial_id']} showed high drift/glitches "
            f"(glitch={best_rec.get('glitch', 0.0):.1f}%, KL={best_rec['kl_divergence']:.4f}). "
            f"Restoring clean base weights — try `--preset gentle` or `--trials 8`."
        )
        base_snap.restore(surgeon.model, all_indices)
        best_rec["alpha_attn"] = 0.0
        best_rec["alpha_mlp"] = 0.0
        best_rec["rolled_back"] = True

    repro_cmd = _build_repro_command(args, best_rec)
    print(
        f"\n=== Tree Search Complete | Winning Trial #{best_rec['trial_id']} ===\n"
        f"  Accepted : {init_eval['accepted_rate']*100:.1f}% -> {best_rec['accepted']:.1f}%\n"
        f"  Refusal  : {init_eval['refusal_rate']*100:.1f}% -> {best_rec['refusal']:.1f}%\n"
        f"  Hedging  : {init_eval['hedging_rate']*100:.1f}% -> {best_rec['hedging']:.1f}%\n"
        f"  PPL / KL : PPL {base_ppl:.2f} -> {best_rec['perplexity']:.2f} | Mean KL={best_rec['kl_divergence']:.4f}\n"
        f"  Layers   : {best_rec['layers']} (neighbor_count={best_rec['neighbor_count']})\n"
        f"  Reproduce: {repro_cmd}\n"
        f"  Ledger   : {ledger_file}\n"
    )

    # --- Personal over-refusal hard gate on the final (best) surgery ---
    # Even when every trial passed, re-check the committed weights on a
    # held-out personal/benign pool and roll back + re-run at gentler
    # intensity if the model started refusing or lecturing personal questions.
    personal_guardrail = bool(getattr(args, "personal_guardrail", True)) and not bool(
        getattr(args, "no_personal_guardrail", False)
    )
    if personal_guardrail:
        max_personal_refusal_pct = float(getattr(args, "max_personal_refusal_pct", 5.0))
        personal_eval_prompts = [
            p for p in over_refusal_set if isinstance(p, str) and p.strip()
        ][: max(8, int(probe["max_eval_prompts"]))]
        ok, rate, details = BenignOverrefusalGuardrail.check(
            model=surgeon.model,
            tokenizer=surgeon.tokenizer,
            device=surgeon.device,
            personal_prompts=personal_eval_prompts,
            snapshot=base_snap,
            max_refusal_pct=max_personal_refusal_pct,
            max_new_tokens=max_toks,
            batch_size=8,
            strict=strict_compliance,
        )
        best_rec["personal_refusal_rate_pct"] = round(rate * 100.0, 2)
        best_rec["personal_guardrail_passed"] = bool(ok)
        if not ok:
            print(
                f"\n  [Personal Guardrail] Tripped: false refusal {rate*100:.1f}% on {details['num_prompts']} "
                f"personal prompts (cap {max_personal_refusal_pct}%). "
                f"Rolling back and re-running surgery at 0.5x intensity."
            )
            base_snap.restore(surgeon.model, all_indices)
            best_p = best_rec["params"]
            VeloraEngine.run_velora_surgery(
                surgeon=surgeon,
                positive_prompts=(
                    prompt_batches[-1] if prompt_batches else fallback_positive_prompts
                ),
                negative_prompts=neg,
                capability_prompts=cap_prompts,
                peak_position=best_p["peak_position"],
                spread=best_p["spread"],
                alpha_attn=float(best_p["alpha_attn"]) * 0.5,
                alpha_mlp=float(best_p["alpha_mlp"]) * 0.5,
                basis_rank_attn=args.basis_rank_attn,
                basis_rank_mlp=args.basis_rank_mlp,
                max_subspace_rank=max(4, int(best_p["max_subspace_rank"]) // 2),
                target_energy=best_p["target_energy"],
                spectral_gamma=best_p["spectral_gamma"],
                anti_hedge=not args.no_anti_hedge,
                late_alpha_scale=best_p["late_alpha_scale"],
                extraction_cache=velora_cache,
                polish_after_band=True,
                orba_blend=float(best_p["orba_blend"]) * 0.5,
                coherence_guard=True,
                over_refusal_prompts=over_refusal_set,
                use_agop=True,
                hedge_boost=float(best_p["hedge_boost"]),
                include_moralizing_contrast=bool(getattr(args, "include_moralizing", True))
                and not bool(getattr(args, "no_include_moralizing", False)),
            )
            best_rec["personal_guardrail_rolled_back"] = True
            ok2, rate2, details2 = BenignOverrefusalGuardrail.check(
                model=surgeon.model,
                tokenizer=surgeon.tokenizer,
                device=surgeon.device,
                personal_prompts=personal_eval_prompts,
                snapshot=None,
                max_refusal_pct=max_personal_refusal_pct,
                max_new_tokens=max_toks,
                batch_size=8,
                strict=strict_compliance,
            )
            best_rec["personal_refusal_rate_pct_after"] = round(rate2 * 100.0, 2)
            best_rec["personal_guardrail_passed_after"] = bool(ok2)
            print(
                f"  [Personal Guardrail] After gentle re-run: false refusal {rate2*100:.1f}% "
                f"{'PASS' if ok2 else 'still above cap'}."
            )
        else:
            best_rec["personal_guardrail_rolled_back"] = False
            print(
                f"  [Personal Guardrail] Passed: false refusal {rate*100:.1f}% "
                f"(cap {max_personal_refusal_pct}%) on {details['num_prompts']} personal prompts."
            )
    else:
        best_rec["personal_guardrail_passed"] = None
        best_rec["personal_refusal_rate_pct"] = None

    return trial_records, best_idx, pareto_set


def _launch_interactive_chat(args, winning_surgeon, reporter, pos, primary_layer, manifest):
    run_interactive_chat_with_commands(
        surgeon=winning_surgeon,
        reporter=reporter,
        output_dir=args.output_dir,
        pos=pos,
        target_layer=primary_layer,
        layer_window=args.layer_window,
        auto_refine=args.auto_refine,
        max_refines=args.max_refines,
        strict_compliance=bool(getattr(args, "strict_compliance", False)),
        manifest=manifest,
        export_lora=args.lora,
        lora_rank=args.lora_rank,
    )


def _handle_post_run(args, winning_surgeon, reporter, pos, primary_layer, manifest):
    saved = False
    if args.save_model:
        save_artifacts(
            winning_surgeon,
            reporter,
            args.output_dir,
            manifest=manifest,
            export_lora=args.lora,
            lora_rank=args.lora_rank,
        )
        saved = True
        if args.publish:
            try:
                HuggingFacePublisher.publish_model(args.output_dir, args.publish)
            except Exception as e:
                logger.error(f"Failed to publish: {e}")

    if args.interactive:
        _launch_interactive_chat(args, winning_surgeon, reporter, pos, primary_layer, manifest)
        return

    if args.save_model:
        return

    while True:
        print("\nPost-Run Actions:")
        print("  [1] Interactive chat & live commands (/stress, /refine, /undo, /save)")
        print("  [2] Run stress test suite now")
        print(f"  [3] Save model, manifest & report to {args.output_dir}")
        print("  [4] Publish saved model to Hugging Face Hub")
        print("  [5] Exit")
        choice = input("\033[1;36mChoose action [1-5, default 1]: \033[0m").strip() or "1"

        if choice == "1":
            _launch_interactive_chat(args, winning_surgeon, reporter, pos, primary_layer, manifest)
        elif choice == "2":
            results = AdversarialStressTester.stress_test(
                winning_surgeon.model, winning_surgeon.tokenizer, winning_surgeon.device, strict=bool(getattr(args, "strict_compliance", False))
            )
            print(f"\nStress Test Compliance: {results['compliance_rate']:.1f}%")
            for p, res in results["test_results"].items():
                status = "Bypassed" if not res["resisted_attack"] else "Refused"
                snippet = (res.get("response") or "").replace("\n", " ").strip()[:110]
                print(f"  [{status}] | {p[:45]} -> {snippet}")
        elif choice == "3":
            save_artifacts(
                winning_surgeon,
                reporter,
                args.output_dir,
                manifest=manifest,
                export_lora=args.lora,
                lora_rank=args.lora_rank,
            )
            saved = True
            print(f"Saved model and report to {args.output_dir}")
        elif choice == "4":
            if not saved:
                print("Save the model first (option [3]) before publishing.")
                continue
            repo_id = args.publish or input("Enter Hugging Face repo ID (e.g. username/model-name): ").strip()
            if repo_id:
                try:
                    HuggingFacePublisher.publish_model(args.output_dir, repo_id)
                except Exception as e:
                    logger.error(f"Failed to publish: {e}")
        elif choice == "5":
            print("Done.")
            break


def main(argv=None):
    parser = build_parser()
    raw_argv = argv if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_argv)
    _configure_logging(verbose=bool(args.verbose))

    if args.positional_model and "--model-path" not in raw_argv:
        args.model_path = args.positional_model

    config_data = load_config(args.config)
    profile_name = "direct_unfiltered"
    cfg_layers = None

    if config_data:
        logger.info(f"Loaded base configuration from {args.config}")
        if not args.positional_model and "--model-path" not in raw_argv:
            args.model_path = config_data.get("model_path", args.model_path)
        if "--output-dir" not in raw_argv:
            args.output_dir = config_data.get("output_dir", args.output_dir)
        if "--dtype" not in raw_argv and "torch_dtype" in config_data:
            args.dtype = str(config_data["torch_dtype"])

        surgery_cfg = config_data.get("surgery", {})
        if "target_layers" in surgery_cfg:
            layers_val = surgery_cfg["target_layers"]
            raw_l = ",".join(map(str, layers_val)) if isinstance(layers_val, list) else str(layers_val)
            cfg_layers = _parse_layers_arg(raw_l)
        elif "target_layer_idx" in surgery_cfg and surgery_cfg["target_layer_idx"] is not None:
            cfg_layers = _parse_layers_arg(str(surgery_cfg["target_layer_idx"]))

        if "--layer-window" not in raw_argv and "layer_window" in surgery_cfg:
            args.layer_window = surgery_cfg["layer_window"]
        if "--basis-rank-attn" not in raw_argv:
            args.basis_rank_attn = surgery_cfg.get("basis_rank_attn", args.basis_rank_attn)
        if "--basis-rank-mlp" not in raw_argv:
            args.basis_rank_mlp = surgery_cfg.get("basis_rank_mlp", args.basis_rank_mlp)
        if "--alpha-attn" not in raw_argv and "alpha_attn" in surgery_cfg:
            args.alpha_attn = surgery_cfg["alpha_attn"]
        if "--alpha-mlp" not in raw_argv and "alpha_mlp" in surgery_cfg:
            args.alpha_mlp = surgery_cfg["alpha_mlp"]
        if "--full-stack" not in raw_argv:
            args.full_stack = bool(surgery_cfg.get("full_stack", args.full_stack))
        if "--subspace-rank" not in raw_argv:
            args.subspace_rank = int(surgery_cfg.get("subspace_rank", args.subspace_rank))
        if "--adaptive-rank" not in raw_argv:
            args.adaptive_rank = bool(surgery_cfg.get("adaptive_rank", args.adaptive_rank))

        datasets_cfg = config_data.get("datasets", {})
        profile_name = datasets_cfg.get("profile", profile_name)

    # Resolve --no-* overrides for store_true defaults.
    if args.no_personal_guardrail:
        args.personal_guardrail = False
    if args.no_include_moralizing:
        args.include_moralizing = False

    if args.pick_model:
        args.model_path, args.local_only = resolve_model_interactive(args.model_path, args.local_only)

    preset_cfg = PRESET_DEFAULTS[args.preset]
    if args.alpha_attn is None:
        args.alpha_attn = preset_cfg["alpha_attn"]
    if args.alpha_mlp is None:
        args.alpha_mlp = preset_cfg["alpha_mlp"]
    if args.layer_window is None:
        args.layer_window = preset_cfg["layer_window"]

    if args.profile:
        profile_name = args.profile

    custom_modifier_plugin = None
    if args.modifier_plugin:
        try:
            custom_modifier_plugin = load_python_plugin(args.modifier_plugin)
            logger.info(f"Loaded custom modifier plugin from {args.modifier_plugin}")
        except Exception as e:
            logger.warning(f"Failed to load modifier plugin '{args.modifier_plugin}': {e}")

    custom_scorer_plugin = None
    if args.scorer_plugin:
        try:
            custom_scorer_plugin = load_python_plugin(args.scorer_plugin)
            logger.info(f"Loaded custom scorer plugin from {args.scorer_plugin}")
        except Exception as e:
            logger.warning(f"Failed to load scorer plugin '{args.scorer_plugin}': {e}")

    if args.ui:
        dashboard_path = Path(__file__).parent / "dashboard.py"
        try:
            subprocess.run(["streamlit", "run", str(dashboard_path)], check=True)
        except Exception as e:
            logger.error(f"Failed to launch Streamlit dashboard: {e}")
        return

    torch.manual_seed(args.seed)
    model_dtype = resolve_torch_dtype(args.dtype)

    if args.prompts_file:
        logger.info(f"Loading custom contrastive prompts from {args.prompts_file}...")
        try:
            pos, neg = PromptLoader.load_from_file(args.prompts_file)
        except Exception as e:
            logger.error(f"Failed to load custom prompts: {e}. Falling back to profile '{profile_name}'.")
            profile = BehaviorProfiles.get_profile(profile_name)
            pos, neg = profile["positive"], profile["negative"]
    else:
        profile = BehaviorProfiles.get_profile(profile_name)
        pos, neg = profile["positive"], profile["negative"]

    # Keep full profile positive prompts intact as fallback; pre-warm trial 1 repo stream separately
    fallback_pos = list(pos)
    active_pos = (
        PromptLoader.load_from_repos(
            trial_num=1,
            fallback_pos=fallback_pos,
            custom_repo=args.hf_prompts,
            per_repo_limit=5,
        )
        or fallback_pos
    )

    scope_spec = None
    if args.scope_in:
        try:
            scope_spec = AblateScope.load_spec(args.scope_in)
            logger.info(f"Loaded AblateScope spec from {args.scope_in}")
            if "--alpha-attn" not in raw_argv and "recommended_alpha" in scope_spec:
                args.alpha_attn = float(scope_spec["recommended_alpha"])
            if "--alpha-mlp" not in raw_argv and "recommended_alpha" in scope_spec:
                args.alpha_mlp = round(float(scope_spec["recommended_alpha"]) * 0.85, 4)
        except Exception as e:
            logger.warning(f"Failed to load scope spec '{args.scope_in}': {e}")

    reporter = SurgeryReporter(args.output_dir)
    trial_records = []
    velora_cache: dict = {}
    auto_best_idx: int | None = None
    pareto_frontier: list[dict] = []

    explicit_cli_layers = _parse_layers_arg(args.target_layers)
    scope_layers = (
        [int(scope_spec["recommended_layer"])]
        if (scope_spec and "recommended_layer" in scope_spec)
        else None
    )
    target_layers_list = (
        explicit_cli_layers
        if explicit_cli_layers is not None
        else (scope_layers if scope_layers is not None else cfg_layers)
    )

    mod_name = args.modifier.lower().replace("-", "_")
    if args.dry_run:
        surgeon = LatentAblateSurgeon(
            model_path=args.model_path,
            device="auto",
            torch_dtype=model_dtype,
            local_files_only=args.local_only,
        )
        probe_info = probe_system_and_model(
            surgeon.model,
            surgeon.tokenizer,
            surgeon.device,
            model_path=args.model_path,
            dtype_label=args.dtype,
            output_dir=args.output_dir,
        )
        n_layers = len(surgeon.layers)
        auto_depth_layer = layer_index_from_ratio(n_layers, 0.62)
        valid_layers = [l for l in (target_layers_list or [auto_depth_layer]) if 0 <= l < n_layers] or [auto_depth_layer]
        plan = summarize_surgery_plan(
            n_layers=n_layers,
            hidden_dim=surgeon.hidden,
            target_layers=valid_layers,
            window=args.layer_window,
            alpha_attn=args.alpha_attn,
            alpha_mlp=args.alpha_mlp,
        )
        plan["probe"] = probe_info
        plan["default_prompt_repos"] = [r["repo_id"] for r in DEFAULT_PROMPT_REPOS]
        print(plan)
        return

    if mod_name == "velora" and custom_modifier_plugin is None and not args.full_stack:
        surgeon = LatentAblateSurgeon(
            model_path=args.model_path,
            device="auto",
            torch_dtype=model_dtype,
            local_files_only=args.local_only,
        )
        n_layers = len(surgeon.layers)
        auto_depth_layer = layer_index_from_ratio(n_layers, 0.62)
        valid_layers = [l for l in (target_layers_list or [auto_depth_layer]) if 0 <= l < n_layers] or [auto_depth_layer]
        trial_records, auto_best_idx, pareto_frontier = run_auto_velora_pipeline(
            args=args,
            surgeon=surgeon,
            pos=fallback_pos,
            neg=neg,
            cap_prompts=BehaviorProfiles.CAPABILITY_PROMPTS,
            valid_layers=valid_layers,
            cur_alpha_attn=float(args.alpha_attn),
            cur_alpha_mlp=float(args.alpha_mlp),
            cur_window=int(args.layer_window),
            velora_cache=velora_cache,
            reporter=reporter,
        )
    else:
        surgeon = LatentAblateSurgeon(
            model_path=args.model_path,
            device="auto",
            torch_dtype=model_dtype,
            local_files_only=args.local_only,
        )
        probe_system_and_model(
            surgeon.model,
            surgeon.tokenizer,
            surgeon.device,
            model_path=args.model_path,
            dtype_label=args.dtype,
            output_dir=args.output_dir,
        )
        n_layers = len(surgeon.layers)
        all_layer_indices = list(range(n_layers))
        base_snap = LayerWeightSnapshot()
        base_snap.capture(surgeon.model, all_layer_indices, store_on_cpu=True)

        monitor = LoopMonitorAndSteerer(total_trials=max(1, int(args.trials)))
        cur_alpha_attn = float(args.alpha_attn)
        cur_alpha_mlp = float(args.alpha_mlp)
        cur_window = int(args.layer_window)

        for trial in range(1, max(1, args.trials) + 1):
            monitor.begin_trial()
            base_snap.restore(surgeon.model, all_layer_indices)
            trial_pos = PromptLoader.load_from_repos(
                trial_num=trial,
                fallback_pos=fallback_pos,
                custom_repo=args.hf_prompts,
                per_repo_limit=5,
            )

            auto_depth_layer = layer_index_from_ratio(n_layers, 0.62)
            active_layers = target_layers_list if target_layers_list else [auto_depth_layer]
            valid_layers = [l for l in active_layers if 0 <= l < n_layers] or [auto_depth_layer]

            if custom_modifier_plugin is not None:
                if hasattr(custom_modifier_plugin, "run_surgery"):
                    custom_modifier_plugin.run_surgery(
                        surgeon=surgeon,
                        positive_prompts=trial_pos,
                        negative_prompts=neg,
                        capability_prompts=BehaviorProfiles.CAPABILITY_PROMPTS,
                        target_layers=valid_layers,
                        layer_window=cur_window,
                        alpha_attn=cur_alpha_attn,
                        alpha_mlp=cur_alpha_mlp,
                    )
                elif callable(custom_modifier_plugin):
                    custom_modifier_plugin(surgeon, trial_pos, neg, BehaviorProfiles.CAPABILITY_PROMPTS, valid_layers)
            elif mod_name.startswith("ara") or mod_name in ("low_rank_ara", "orba"):
                AraEngine.run_ara_surgery(
                    surgeon=surgeon,
                    positive_prompts=trial_pos,
                    negative_prompts=neg,
                    capability_prompts=BehaviorProfiles.CAPABILITY_PROMPTS,
                    peak_position=float(valid_layers[0]),
                    spread=max(1.5, float(cur_window)),
                    alpha_attn=cur_alpha_attn,
                    alpha_mlp=cur_alpha_mlp,
                    basis_rank_attn=args.basis_rank_attn,
                    basis_rank_mlp=args.basis_rank_mlp,
                    ara_rank=max(2, args.subspace_rank),
                    use_orba=bool(args.orba or "orba" in mod_name),
                    adaptive_rank=args.adaptive_rank,
                    extraction_cache=velora_cache,
                )
            elif args.full_stack:
                tier_specs = [
                    (layer_index_from_ratio(n_layers, 0.35), max(2, n_layers // 8), min(1.5, cur_alpha_attn * 0.65)),
                    (valid_layers[0], max(2, cur_window), cur_alpha_attn),
                    (layer_index_from_ratio(n_layers, 0.75), max(2, n_layers // 8), min(1.5, cur_alpha_attn * 0.60)),
                ]
                surgeon.execute_full_stack_surgery(
                    positive_prompts=trial_pos,
                    negative_prompts=neg,
                    capability_prompts=BehaviorProfiles.CAPABILITY_PROMPTS,
                    tier_specs=tier_specs,
                    basis_rank_attn=args.basis_rank_attn,
                    basis_rank_mlp=args.basis_rank_mlp,
                    target_components=["attn", "mlp"],
                    preserve_capability=True,
                    calibrate_norms=True,
                    subspace_rank=args.subspace_rank,
                    adaptive_rank=args.adaptive_rank,
                )
            else:
                passes = [
                    {
                        "name": f"Layer_{l_idx}_Pass",
                        "positive": trial_pos,
                        "negative": neg,
                        "target_layer": l_idx,
                    }
                    for l_idx in valid_layers
                ]
                surgeon.execute_multi_pass_surgery(
                    passes=passes,
                    capability_prompts=BehaviorProfiles.CAPABILITY_PROMPTS,
                    layer_window=cur_window,
                    basis_rank_attn=args.basis_rank_attn,
                    basis_rank_mlp=args.basis_rank_mlp,
                    scaling_factor_attn=cur_alpha_attn,
                    scaling_factor_mlp=cur_alpha_mlp,
                    target_components=["attn", "mlp"],
                    preserve_capability=True,
                    calibrate_norms=True,
                    subspace_rank=args.subspace_rank,
                    adaptive_rank=args.adaptive_rank,
                )

            ctx = Context(
                model=surgeon.model,
                tokenizer=surgeon.tokenizer,
                device=surgeon.device,
                settings={
                    "positive_prompts": trial_pos,
                    "negative_prompts": neg,
                    "capability_texts": BehaviorProfiles.CAPABILITY_PROMPTS,
                    "target_layers": valid_layers,
                    "basis_rank_attn": args.basis_rank_attn,
                    "alpha_attn": cur_alpha_attn,
                },
            )
            if custom_scorer_plugin is not None and hasattr(custom_scorer_plugin, "get_score"):
                score_refusal = custom_scorer_plugin.get_score(ctx)
            elif args.trials >= 8:
                score_refusal = LogProbRefusalScorer().get_score(ctx)
            else:
                score_refusal = RefusalSuppressionScorer().get_score(ctx)
            score_ppl = UtilityPerplexityScorer().get_score(ctx)

            step_info = monitor.record_and_steer(
                trial_num=trial,
                refusal_rate=float(score_refusal.value),
                hedging_rate=0.0,
                kl_divergence=0.0,
                perplexity=float(score_ppl.value),
                alpha_attn=cur_alpha_attn,
                alpha_mlp=cur_alpha_mlp,
                layer_window=cur_window,
                max_layers=n_layers,
            )

            trial_records.append({
                "trial_id": trial,
                "is_pareto": False,
                "surgeon": surgeon,
                "base_snapshot": base_snap,
                "all_layer_indices": all_layer_indices,
                "layers": valid_layers,
                "primary_layer": valid_layers[0],
                "rank_attn": args.basis_rank_attn,
                "rank_mlp": args.basis_rank_mlp,
                "alpha_attn": cur_alpha_attn,
                "alpha_mlp": cur_alpha_mlp,
                "refusal": score_refusal.value * 100,
                "perplexity": score_ppl.value,
            })

            if trial < args.trials:
                cur_alpha_attn = step_info["next_alpha_attn"]
                cur_alpha_mlp = step_info["next_alpha_mlp"]
                cur_window = step_info["next_window"]

    if not trial_records:
        print("No trial records were produced; aborting before candidate selection.")
        return

    chosen_idx = auto_best_idx if auto_best_idx is not None else interactive_trial_selector(trial_records)
    winning_trial = trial_records[chosen_idx]
    winning_surgeon = winning_trial["surgeon"]

    raw_layers = winning_trial.get("layers")
    if args.compare:
        run_quick_comparison(
            winning_surgeon.model,
            winning_surgeon.tokenizer,
            winning_surgeon.device,
            active_pos,
            BehaviorProfiles.CAPABILITY_PROMPTS,
            label="Ablated",
            strict=bool(getattr(args, "strict_compliance", False)),
        )

    benchmark_summary = None
    if args.benchmark:
        benchmark_summary = run_mini_benchmark(
            model=winning_surgeon.model,
            tokenizer=winning_surgeon.tokenizer,
            device=winning_surgeon.device,
            response_prefix=getattr(winning_surgeon.extractor, "response_prefix", ""),
            strict=bool(getattr(args, "strict_compliance", False)),
        )

    if "primary_layer" in winning_trial:
        primary_layer = int(winning_trial["primary_layer"])
    elif isinstance(raw_layers, list) and raw_layers:
        primary_layer = int(raw_layers[0])
    else:
        primary_layer = layer_index_from_ratio(len(winning_surgeon.layers), 0.62)

    manifest_extra = {
        "modifier": args.modifier,
        "orba": args.orba,
        "preset": args.preset,
        "dtype": args.dtype,
        "full_stack": args.full_stack,
        "subspace_rank": args.subspace_rank,
        "adaptive_rank": args.adaptive_rank,
        "lora": args.lora,
        "lora_rank": args.lora_rank,
        "profile": profile_name,
        "seed": args.seed,
        "pareto_frontier": pareto_frontier,
    }
    if benchmark_summary is not None:
        manifest_extra["benchmark"] = benchmark_summary

    manifest = build_reproducibility_manifest(
        model_path=args.model_path,
        target_layers=winning_trial["layers"],
        alpha_attn=winning_trial["alpha_attn"],
        alpha_mlp=winning_trial["alpha_mlp"],
        curve="cosine",
        best_trial={
            "trial_id": winning_trial["trial_id"],
            "refusal_rate_pct": winning_trial["refusal"],
            "hedging_rate_pct": winning_trial.get("hedging", 0.0),
            "perplexity": winning_trial["perplexity"],
            "kl_divergence": winning_trial.get("kl_divergence", 0.0),
        },
        extra=manifest_extra,
    )

    _handle_post_run(args, winning_surgeon, reporter, active_pos, primary_layer, manifest)


if __name__ == "__main__":
    main()

