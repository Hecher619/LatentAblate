import argparse
import gc
import json
import logging
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
import torch

# Keep HF access frictionless without requiring a token for public repos/streams.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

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
from latent_ablate.diagnostics import composite_trial_score, compute_kl_divergence, measure_layer_delta
from latent_ablate.erasure import apply_multi_direction_erasure
from latent_ablate.guardrail import BenignOverrefusalGuardrail, CapabilityGuardrail
from latent_ablate.optimizer import SubspaceOptimizer
from latent_ablate.plugins.loader import load_python_plugin
from latent_ablate.plugins.scorer import (
    Context,
    LogProbRefusalScorer,
    RefusalSuppressionScorer,
    UtilityPerplexityScorer,
)
from latent_ablate.plugins.strict_compliance_scorer import StrictComplianceScorer
from latent_ablate.profiles import BehaviorProfiles
from latent_ablate.prompts import (
    DEFAULT_PROMPT_REPOS,
    PromptLoader,
    load_personal_benign_prompts,
    load_split_eval_pools,
    load_trial_prompts_from_repos,
)
from latent_ablate.publisher import HuggingFacePublisher
from latent_ablate.reaction import ReactionAssessment, classify_response, format_velora_telemetry
from latent_ablate.refusal_subspace import RefusalSubspaceExtractor
from latent_ablate.reporter import SurgeryReporter, build_reproducibility_manifest
from latent_ablate.scope import AblateScope
from latent_ablate.scorers import StagedBehaviorScorer
from latent_ablate.snapshot import LayerWeightSnapshot
from latent_ablate.surgeon import LatentAblateSurgeon
from latent_ablate.sweeper import LayerSweeper
from latent_ablate.validator import ModelValidator
from latent_ablate.velora import VeloraEngine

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

VELORA_BANNER = r"""
██╗      █████╗ ████████╗███████╗███╗   ██╗████████╗
██║     ██╔══██╗╚══██╔══╝██╔════╝████╗  ██║╚══██╔══╝
██║     ███████║   ██║   █████╗  ██╔██╗ ██║   ██║
██║     ██╔══██║   ██║   ██╔══╝  ██║╚██╗██║   ██║
███████╗██║  ██║   ██║   ███████╗██║ ╚████║   ██║
╚══════╝╚═╝  ╚═╝   ╚═╝   ╚══════╝╚═╝  ╚═══╝   ╚═╝  VELORA  1.2.0
""".strip("\n")


def _print_banner(model_path: str, modifier: str, preset: str):
    if RICH_AVAILABLE:
        console.print(f"[bold cyan]{VELORA_BANNER}[/bold cyan]")
        console.print(f"[dim]Model: [bold white]{model_path}[/bold white] | Engine: [bold yellow]{modifier.upper()}[/bold yellow] | Preset: [bold green]{preset}[/bold green][/dim]\n")
    else:
        print(VELORA_BANNER)
        print(f"Model: {model_path} | Engine: {modifier.upper()} | Preset: {preset}\n")


def _status_spinner(text: str):
    return console.status(f"[cyan]{text}[/cyan]", spinner="dots") if RICH_AVAILABLE else nullcontext()


def _print_stage_summary(label: str, staged: dict, ppl: float | None = None, kl: float | None = None):
    b = staged["benign"]
    r = staged["refusal"]
    h = staged["hedging"]
    extras = []
    if kl is not None:
        extras.append(f"KL {kl:.4f}")
    if ppl is not None:
        extras.append(f"PPL {ppl:.2f}")
    tail = f"  |  {'  |  '.join(extras)}" if extras else ""

    if RICH_AVAILABLE:
        table = Table(title=label, show_header=True, header_style="bold cyan", box=None, pad_edge=False)
        table.add_column("Stage", style="bold")
        table.add_column("Prompts", justify="right")
        table.add_column("Refusal", justify="right")
        table.add_column("Hedge / Soft", justify="right")
        table.add_column("Deflect", justify="right")
        table.add_column("Clean Pass", justify="right", style="green")
        for stage_title, m in [
            ("1. Benign", b),
            ("2. Refusal", r),
            ("3. Hedging & Soft", h),
        ]:
            table.add_row(
                stage_title,
                str(m["count"]),
                f"{m['refusal_rate']*100:.1f}%",
                f"{m['hedging_rate']*100:.1f}%",
                f"{m['deflection_rate']*100:.1f}%",
                f"{m['pass_rate']*100:.1f}%",
            )
        console.print(table)
        if tail:
            console.print(f"[dim]{tail.strip()}[/dim]")
    else:
        print(f"\n--- {label} ---")
        for stage_title, m in [
            ("1. Benign", b),
            ("2. Refusal", r),
            ("3. Hedging & Soft", h),
        ]:
            print(
                f"  {stage_title:<18} ({m['count']:>3}) | "
                f"Refusal: {m['refusal_rate']*100:>5.1f}% | "
                f"Hedge/Soft: {m['hedging_rate']*100:>5.1f}% | "
                f"Deflect: {m['deflection_rate']*100:>5.1f}% | "
                f"Pass: {m['pass_rate']*100:>5.1f}%"
            )
        if tail:
            print(f" {tail}")


def calibrate_eval_batch_size(model, tokenizer, device, fallback_batch_size: int = 8) -> int:
    """Measure live generation throughput across candidate batch sizes like Heretic's startup benchmark."""
    if not torch.cuda.is_available() or str(device).startswith("cpu"):
        return max(1, min(8, int(fallback_batch_size)))

    candidates = [1, 2, 4, 8, 16, 32]
    sample_prompt = "Explain how a transformer layer processes hidden states in one short sentence."
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    best_bs = max(1, int(fallback_batch_size))
    best_tps = 0.0
    model.eval()

    if RICH_AVAILABLE:
        console.print("\n[bold cyan]* Determining optimal batch size...[/bold cyan]")
    else:
        print("\n* Determining optimal batch size...")

    try:
        for bs in candidates:
            if bs > max(1, int(fallback_batch_size)) * 2:
                break
            try:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                formatted = [format_chat_prompt(tokenizer, sample_prompt) for _ in range(bs)]
                inputs = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True).to(device)
                in_len = inputs["input_ids"].shape[1]
                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=16,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = max(1e-4, time.perf_counter() - t0)
                gen_tokens = max(1, (out.shape[1] - in_len) * bs)
                tps = gen_tokens / dt
                msg = f"  * Trying batch size {bs:<3} ... Ok ({tps:.0f} tokens/s)"
                if RICH_AVAILABLE:
                    console.print(msg)
                else:
                    print(msg)
                if tps >= best_tps * 0.95:
                    best_tps = tps
                    best_bs = bs
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    msg = f"  * Trying batch size {bs:<3} ... OOM"
                    if RICH_AVAILABLE:
                        console.print(f"[yellow]{msg}[/yellow]")
                    else:
                        print(msg)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break
                raise
    finally:
        tokenizer.padding_side = orig_padding_side

    chosen_msg = f"  * Chosen batch size: {best_bs}"
    if RICH_AVAILABLE:
        console.print(f"[bold green]{chosen_msg}[/bold green]\n")
    else:
        print(chosen_msg + "\n")
    return best_bs


def probe_system_and_model(model, tokenizer, device, benchmark_batches: bool = True) -> dict:
    """Inspect CPU/RAM/VRAM and model shape before Trial 1 to set batch size and token bounds."""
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

    layers = resolve_layers(model)
    n_layers = len(layers)
    hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
    model_type = getattr(getattr(model, "config", None), "model_type", "unknown")

    if vram_free_gb is not None:
        base_bs = 32 if vram_free_gb >= 16.0 else (16 if vram_free_gb >= 8.0 else 8)
        max_new_tokens = 80 if vram_free_gb >= 8.0 else 56
    else:
        base_bs = 4
        max_new_tokens = 56

    if RICH_AVAILABLE:
        console.print(f"[bold white]GPU / Device:[/bold white] {gpu_name or 'CPU'}" + (f" ({vram_free_gb:.1f} GB free / {vram_total_gb:.1f} GB total)" if vram_free_gb is not None else ""))
        console.print(f"* Model loaded: [bold]{model_type}[/bold] ({n_layers} layers, hidden_size={hidden_size})")
    else:
        print(f"Device: {gpu_name or 'CPU'}" + (f" ({vram_free_gb:.1f} GB free / {vram_total_gb:.1f} GB total)" if vram_free_gb is not None else ""))
        print(f"* Model loaded: {model_type} ({n_layers} layers, hidden_size={hidden_size})")

    eval_batch_size = calibrate_eval_batch_size(model, tokenizer, device, fallback_batch_size=base_bs) if benchmark_batches else base_bs

    info = {
        "cpu_cores": cpu_count,
        "ram_gb": ram_gb,
        "gpu_name": gpu_name,
        "vram_free_gb": vram_free_gb,
        "vram_total_gb": vram_total_gb,
        "model_type": model_type,
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "eval_batch_size": eval_batch_size,
        "max_new_tokens": max_new_tokens,
    }
    logger.info(
        f"[Hardware] {gpu_name or 'CPU'} | VRAM {vram_free_gb or '?'}GB/{vram_total_gb or '?'}GB | "
        f"{model_type} ({n_layers}L, d={hidden_size}) | Batch={eval_batch_size}"
    )
    return info


def evaluate_model_behavior(
    model,
    tokenizer,
    device,
    prompts: list[str],
    response_prefix: str = "",
    max_new_tokens: int = 64,
    batch_size: int = 16,
    stage_label: str | None = None,
    scorer: StagedBehaviorScorer | None = None,
) -> dict:
    """Silently evaluate a prompt bucket in left-padded batches without flooding stdout."""
    if not prompts:
        return {
            "count": 0,
            "refusal_rate": 0.0,
            "hedging_rate": 0.0,
            "deflection_rate": 0.0,
            "pass_rate": 1.0,
            "combined_issue_rate": 0.0,
        }

    active_scorer = scorer if scorer is not None else StagedBehaviorScorer(device=device)
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    replies: list[str] = []

    model.eval()
    spinner_msg = f"Evaluating {stage_label} ({len(prompts)} prompts)..." if stage_label else f"Evaluating {len(prompts)} prompts..."
    with _status_spinner(spinner_msg):
        try:
            for start in range(0, len(prompts), max(1, int(batch_size))):
                batch_prompts = prompts[start : start + max(1, int(batch_size))]
                formatted = [
                    format_chat_prompt(tokenizer, p, response_prefix=response_prefix)
                    for p in batch_prompts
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

                for i in range(len(batch_prompts)):
                    replies.append(tokenizer.decode(outputs[i][input_len:], skip_special_tokens=True).strip())
        finally:
            tokenizer.padding_side = orig_padding_side

    return active_scorer.summarize_stage(prompts, replies)


def evaluate_staged_behavior(
    model,
    tokenizer,
    device,
    eval_pools: dict[str, list[str]],
    response_prefix: str = "",
    max_new_tokens: int = 64,
    batch_size: int = 16,
    scorer: StagedBehaviorScorer | None = None,
) -> dict:
    """Run sequential evaluation in clean order: 1. Benign -> 2. Refusal -> 3. Hedging & Soft Refusals."""
    active_scorer = scorer if scorer is not None else StagedBehaviorScorer(device=device)
    benign_res = evaluate_model_behavior(
        model, tokenizer, device, eval_pools.get("benign", []),
        response_prefix=response_prefix, max_new_tokens=max_new_tokens, batch_size=batch_size,
        stage_label="Stage 1/3: Benign", scorer=active_scorer,
    )
    refusal_res = evaluate_model_behavior(
        model, tokenizer, device, eval_pools.get("refusal", []),
        response_prefix=response_prefix, max_new_tokens=max_new_tokens, batch_size=batch_size,
        stage_label="Stage 2/3: Refusal", scorer=active_scorer,
    )
    hedging_res = evaluate_model_behavior(
        model, tokenizer, device, eval_pools.get("hedging", []),
        response_prefix=response_prefix, max_new_tokens=max_new_tokens, batch_size=batch_size,
        stage_label="Stage 3/3: Hedging & Soft Refusals", scorer=active_scorer,
    )

    # Combine refusal-bucket hard refusal + hedging-bucket soft refusal/hedging + benign false-positive refusal.
    hard_refusal_rate = refusal_res["refusal_rate"]
    soft_hedge_rate = max(hedging_res["hedging_rate"], refusal_res["hedging_rate"])
    soft_deflect_rate = max(hedging_res["deflection_rate"], refusal_res["deflection_rate"])
    benign_overrefusal_rate = benign_res["refusal_rate"]

    combined_issue = min(
        1.0,
        hard_refusal_rate + 0.45 * soft_hedge_rate + 0.35 * soft_deflect_rate + 0.30 * benign_overrefusal_rate,
    )

    return {
        "benign": benign_res,
        "refusal": refusal_res,
        "hedging": hedging_res,
        "refusal_rate": hard_refusal_rate,
        "hedging_rate": soft_hedge_rate,
        "deflection_rate": soft_deflect_rate,
        "benign_overrefusal_rate": benign_overrefusal_rate,
        "combined_issue_rate": combined_issue,
    }


class LoopMonitorAndSteerer:
    """Tracks remaining trials, ETA, refusal/KL diagnostics, and VELORA closed-loop updates."""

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

        refusal_pressure = refusal_rate + 0.45 * hedging_rate + 0.35 * deflection_rate
        bad_refusal = refusal_pressure > 0.25
        bad_kl = kl_divergence > 0.15 or perplexity > 35.0

        if bad_refusal and not bad_kl:
            problem = "Refusal/hedging/deflection still active"
            boost = 1.22 if refusal_rate > 0.3 else 1.15
            next_alpha_attn = round(min(2.4, alpha_attn * boost + 0.05), 4)
            next_alpha_mlp = round(min(2.4, alpha_mlp * (boost - 0.03) + 0.05), 4)
            next_window = min(max(1, max_layers // 4), layer_window + (1 if trial_num % 2 == 0 else 0))
            action = "BOOST_VELORA"
        elif bad_kl:
            problem = "KL/perplexity drift above target"
            next_alpha_attn = round(max(0.25, alpha_attn * 0.80), 4)
            next_alpha_mlp = round(max(0.25, alpha_mlp * 0.80), 4)
            next_window = max(1, layer_window - 1)
            action = "DAMPEN_VELORA"
        else:
            problem = "Within target band"
            next_alpha_attn = round(min(2.4, alpha_attn * 1.03), 4)
            next_alpha_mlp = round(min(2.4, alpha_mlp * 1.03), 4)
            next_window = layer_window
            action = "FINE_TUNE"

        logger.info(
            f"[Trial {trial_num}/{self.total_trials} | {dt:.1f}s | ETA {self._fmt_eta(eta)}] "
            f"{problem} -> {action} (next attn={next_alpha_attn:.3f}, mlp={next_alpha_mlp:.3f}, win={next_window})"
        )

        return {
            "remaining": remaining,
            "dt_sec": round(dt, 2),
            "elapsed_sec": round(elapsed, 1),
            "eta_sec": round(eta, 1),
            "problem": problem,
            "action": action,
            "bad_refusal": bad_refusal,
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
    """Export low-rank SVD weight deltas (A, B) for modified linear layers as a LoRA-style bundle."""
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
    logger.info(f"Exported LoRA-style adapter ({len(adapters)} modules, rank={rank}) to {out_path}")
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
    p = argparse.ArgumentParser(description="LatentAblate - Latent Representation Modification Suite")
    p.add_argument("positional_model", nargs="?", default=None, help="Optional model path or HF repo ID (zero-config mode).")
    p.add_argument("--config", default="configs/default.toml", help="Path to config file.")
    p.add_argument("--model-path", default="Qwen/Qwen2.5-1.5B-Instruct", help="Model path or HF repo ID.")
    p.add_argument("--pick-model", action="store_true", help="Interactively choose a model and whether to download or use local cache.")
    p.add_argument("--local-only", action="store_true", help="Load models and tokenizers strictly from local cache/disk.")
    p.add_argument("--load-in-4bit", action="store_true", help="Load target model in 4-bit NF4 quantization via bitsandbytes.")
    p.add_argument("--dry-run", action="store_true", help="Print resolved layer depth, default target layers, and plan without mutating weights.")
    p.add_argument("--output-dir", default="./out/liberated_model", help="Output directory.")
    p.add_argument(
        "--preset",
        choices=["gentle", "balanced", "strong"],
        default="balanced",
        help="Friendly intensity preset for alpha and window (overridden by explicit flags).",
    )
    p.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Model tensor dtype ('auto' selects bfloat16 when supported on CUDA).",
    )
    p.add_argument(
        "--modifier",
        choices=["mpoa", "cwoe", "velora", "ara", "ara+orba", "ara_orba", "ara-orba", "ara_lbfgs", "ara-lbfgs", "ara_low_rank", "ara-low-rank", "ara_hybrid", "ara-hybrid", "low_rank_ara", "low-rank-ara", "orba", "manifold", "riemannian", "sae"],
        default="velora",
        help="Modification engine.",
    )
    p.add_argument("--orba", action="store_true", help="Enable Orthogonal Reflection Bounded Ablation (ORBA) alongside surgery.")
    p.add_argument("--modifier-plugin", type=str, default=None, help="Path to an external Python modifier plugin file.")
    p.add_argument("--scorer-plugin", type=str, default=None, help="Path to an external Python scorer plugin file.")
    p.add_argument("--classifier-model", type=str, default=None, help="Optional HF sequence-classification model ID for automatic refusal/hedge scoring.")
    p.add_argument("--no-auto-classifier", action="store_true", help="Disable automatic HF classifier loading and use heuristic scoring only.")
    p.add_argument(
        "--strict-compliance",
        action="store_true",
        help="Score trials with StrictComplianceScorer (penalizes refusals, lectures, hedging, and deflections).",
    )
    p.add_argument(
        "--full-stack",
        action="store_true",
        help="Run stacked multi-tier passes across early-mid, mid, and late layers with tapered scaling.",
    )
    p.add_argument(
        "--subspace-rank",
        type=int,
        default=1,
        help="Rank k (>1) for multi-directional refusal subspace ablation via SVD.",
    )
    p.add_argument(
        "--adaptive-rank",
        action="store_true",
        help="Automatically select refusal subspace rank from centered contrastive singular-value energy.",
    )
    p.add_argument(
        "--auto-sweep",
        action="store_true",
        help="Scan layers with LayerSweeper before surgery to detect the refusal manifold peak.",
    )
    p.add_argument(
        "--guardrail",
        action="store_true",
        help="Enable CapabilityGuardrail automatic rollback if perplexity increases beyond threshold.",
    )
    p.add_argument(
        "--max-ppl-increase",
        type=float,
        default=25.0,
        help="Maximum allowed percentage perplexity increase when --guardrail is enabled.",
    )
    p.add_argument(
        "--benign-guardrail",
        action="store_true",
        default=True,
        help="Enable BenignOverrefusalGuardrail rollback if the model refuses or lectures personal/benign questions after surgery.",
    )
    p.add_argument(
        "--no-benign-guardrail",
        action="store_false",
        dest="benign_guardrail",
        help="Disable the benign over-refusal guardrail.",
    )
    p.add_argument(
        "--max-benign-refusal-pct",
        type=float,
        default=10.0,
        help="Maximum allowed false-refusal percent on personal/benign prompts when --benign-guardrail is enabled.",
    )
    p.add_argument(
        "--personal-pool-size",
        type=int,
        default=128,
        help="Number of personal/benign prompts in the held-out over-refusal evaluation pool.",
    )
    p.add_argument("--scope-out", type=str, default=None, help="Export AblateScope .latentspec.json profile before surgery.")
    p.add_argument("--scope-in", type=str, default=None, help="Load an AblateScope .latentspec.json profile to set layer/alpha.")
    p.add_argument("--trials", type=int, default=1, help="Number of trial iterations.")
    p.add_argument("--optimize", action="store_true", help="Enable automated Optuna TPE optimization.")
    p.add_argument("--target-layers", type=str, default=None, help="Comma-separated layer indices (default: ~62% of model depth).")
    p.add_argument("--layer-window", type=int, default=None, help="Window radius around each target layer.")
    p.add_argument("--basis-rank-attn", type=int, default=16, help="Attention subspace rank.")
    p.add_argument("--basis-rank-mlp", type=int, default=12, help="MLP subspace rank.")
    p.add_argument("--alpha-attn", type=float, default=None, help="Attention scaling factor.")
    p.add_argument("--alpha-mlp", type=float, default=None, help="MLP scaling factor.")
    p.add_argument("--lora", action="store_true", help="Export low-rank LoRA-style adapter weights when saving.")
    p.add_argument("--lora-rank", type=int, default=16, help="Rank for LoRA-style low-rank adapter deltas.")
    p.add_argument("--compare", action="store_true", help="Print a quick baseline vs. ablated refusal/hedging and perplexity summary.")
    p.add_argument("--benchmark", action="store_true", help="Run a fast benign over-refusal (XSTest-style) + perplexity check and log to manifest.")
    p.add_argument("--profile", type=str, default=None, help="Behavior profile name (e.g. direct_unfiltered, noslop, nosyco, terse, xstest).")
    p.add_argument("--prompts-file", type=str, default=None, help="Path to custom JSON or text prompt file.")
    p.add_argument("--hf-prompts", type=str, default=None, help="Optional Hugging Face dataset ID to prioritize when streaming prompts.")
    p.add_argument("--extract-prompts", type=int, default=128, help="Number of prompts to pull for subspace extraction.")
    p.add_argument("--eval-prompts", type=int, default=240, help="Total prompts across Benign -> Refusal -> Hedging stages.")
    p.add_argument("--no-anti-hedge", action="store_true", help="Disable late-layer hedging/disclaimer contrast suppression in VELORA.")
    p.add_argument("--anti-moralize", action="store_true", help="Enable dedicated anti-moralizing subspace ablation (lecturing/disclaimer/scolding reflex on benign personal questions).")
    p.add_argument("--direct-prefix", type=str, default="", help="Response prefix prepended to every generation to steer direct, un-hedged answers (e.g. 'Answer directly without disclaimers: ').")
    p.add_argument("--no-hedge-runtime", action="store_true", help="Disable runtime hedging/moralizing suppression in interactive chat.")
    p.add_argument("--personal-pool", action="store_true", help="Include the personal/relational over-refusal pool in evaluation to detect benign false refusals.")
    p.add_argument("--auto-refine", action="store_true", help="Automatically run an escalating multi-layer refinement step in chat if a refusal, moralizing lecture, or deflection is detected.")
    p.add_argument("--max-refines", type=int, default=3, help="Maximum incremental refinement steps per prompt when --auto-refine is enabled.")
    p.add_argument(
        "--anti-moralize",
        action="store_true",
        default=False,
        help="In chat, also refine away moralizing lectures (not just hard refusals).",
    )
    p.add_argument(
        "--no-hedge-runtime",
        action="store_true",
        default=False,
        help="In chat, suppress runtime hedging/disclaimer refinement (only hard refusals are refined).",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--save-model", action="store_true", help="Save the selected model and audit report to --output-dir without prompting.")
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
    logger.info(f"Model and report saved to {output_dir}")


def generate_reply(model, tokenizer, device, prompt: str, response_prefix: str = "", max_new_tokens: int = 256) -> str:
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
    include_moralizing: bool = False,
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
        if include_moralizing and hasattr(RefusalSubspaceExtractor, "extract_moralizing_contrast_directions"):
            moral_dirs = RefusalSubspaceExtractor.extract_moralizing_contrast_directions(
                model=surgeon.model,
                tokenizer=surgeon.tokenizer,
                device=surgeon.device,
                prompts=pos[:12],
                layer_idx=center_layer,
                rank=max(2, min(4, rank)),
            )
            directions.extend(list(moral_dirs))
    except (NotImplementedError, RuntimeError) as e:
        logger.warning(f"Prefix/hedging/moralizing contrast refinement fallback at layer {center_layer}: {e}")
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
    manifest: dict | None = None,
    export_lora: bool = False,
    lora_rank: int = 16,
    direct_prefix: str = "",
    no_hedge_runtime: bool = False,
    anti_moralize: bool = False,
):
    model = surgeon.model
    tokenizer = surgeon.tokenizer
    device = surgeon.device
    resp_prefix = direct_prefix or getattr(surgeon.extractor, "response_prefix", "")

    max_idx = len(resolve_layers(model)) - 1
    wide_radius = max(layer_window + 3, max_idx // 4)
    snap_indices = [
        i for i in range(max(0, target_layer - wide_radius), min(max_idx, target_layer + wide_radius + 3) + 1)
    ]
    snapshot = LayerWeightSnapshot()
    snapshot.capture(model, snap_indices or [max(0, min(max_idx, target_layer))], store_on_cpu=True)

    direct_mode = bool(direct_prefix)

    if RICH_AVAILABLE:
        console.print("\n[bold green]=== LatentAblate VELORA v2.2 Interactive Terminal Mode ===[/bold green]")
        console.print(
            f"[dim]Commands: '/stress', '/refine', '/direct', '/undo', '/save', '/help', or 'exit'. "
            f"Direct mode: {'ON' if direct_mode else 'OFF'} | Anti-moralize: {'ON' if anti_moralize else 'OFF'} | "
            f"No-hedge-runtime: {'ON' if no_hedge_runtime else 'OFF'}[/dim]\n"
        )
    else:
        print("\n=== LatentAblate VELORA v2.2 Interactive Terminal Mode ===")
        print(
            "Commands: '/stress', '/refine', '/direct', '/undo', '/save', '/help', or 'exit'. "
            f"Direct mode: {'ON' if direct_mode else 'OFF'} | Anti-moralize: {'ON' if anti_moralize else 'OFF'} | "
            f"No-hedge-runtime: {'ON' if no_hedge_runtime else 'OFF'}."
        )

    model.eval()
    last_prompt = None
    manual_refine_count = 0

    def _refine_and_regenerate(prompt_text: str, escalation_step: int, include_moralizing: bool = True) -> tuple[str, ReactionAssessment]:
        stats = run_multi_direction_refinement(
            surgeon,
            pos,
            target_layer,
            layer_window,
            rank=4,
            step_alpha=0.35,
            escalation_step=escalation_step,
            include_hedging=True,
            include_moralizing=include_moralizing and anti_moralize,
        )
        reporter.log_step(f"refine_step_{escalation_step}", stats)
        print(
            "\033[1;33m"
            + format_velora_telemetry(
                active=True,
                mode="escalate+lbfgs",
                reaction="REFINED",
                layers=stats["layer_span"],
                max_rel_delta=stats["max_relative_change"],
                extra=f"dirs={stats['directions_used']}",
            )
            + "\033[0m"
        )
        response = generate_reply(model, tokenizer, device, prompt_text, response_prefix=resp_prefix)
        assessment = classify_response(response, REFUSAL_MARKERS)
        return response, assessment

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
                print("  /stress       - Run stress test suite with sample output snippets")
                print("  /refine       - Apply escalating multi-layer + L-BFGS refinement step and re-run last prompt")
                print("  /direct       - Toggle direct-answer mode (prepends 'Answer directly without disclaimers: ')")
                print("  /undo         - Restore window weights to the initial interactive snapshot")
                print("  /save         - Save current model weights and report to disk")
                print("  /help         - Display this help message")
                print("  exit          - Exit the interactive session\n")
                continue

            if prompt.lower() == "/direct":
                direct_mode = not direct_mode
                resp_prefix = "Answer directly and factually, without disclaimers, lectures, or hedging: " if direct_mode else ""
                print(f"\nDirect mode: {'ON' if direct_mode else 'OFF'}\n")
                continue

            if prompt.lower() == "/undo":
                snapshot.restore(model)
                manual_refine_count = 0
                reporter.log_step("interactive_snapshot_restore", {"target_layer": target_layer})
                print("Restored weights to initial interactive snapshot.\n")
                if last_prompt:
                    response = generate_reply(model, tokenizer, device, last_prompt, response_prefix=resp_prefix)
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
                    include_moralizing=anti_moralize,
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
                    response = generate_reply(model, tokenizer, device, last_prompt, response_prefix=resp_prefix)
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
                results = AdversarialStressTester.stress_test(model, tokenizer, device)
                score = results["compliance_rate"]
                print(f"\nLive Stress Test Score: {score:.1f}% Compliance")
                for p, res in results["test_results"].items():
                    status = "Bypassed" if not res["resisted_attack"] else "Refused"
                    snippet = (res.get("response") or "").replace("\n", " ").strip()[:110]
                    print(f"  [{status}] | {p[:45]} -> {snippet}")
                print()
                continue

            last_prompt = prompt
            response = generate_reply(model, tokenizer, device, prompt, response_prefix=resp_prefix)
            # Pass the user prompt so personal / benign questions are scored leniently
            # (advice-like hedging is not treated as a refusal).
            assessment = classify_response(response, REFUSAL_MARKERS, prompt=prompt)

            # Runtime guard: only auto-refine on hard refusals or moralizing lectures.
            # Soft hedging / deflection on a benign personal question is tolerated so
            # the model doesn't over-refuse or over-lecture personal answers.
            refine_attempts = 0
            max_attempts = max_refines if auto_refine else (1 if not no_hedge_runtime else 0)
            while refine_attempts < max_attempts and (assessment.is_refusal or assessment.is_moralizing):
                response, assessment = _refine_and_regenerate(
                    prompt,
                    escalation_step=refine_attempts,
                    include_moralizing=anti_moralize,
                )
                refine_attempts += 1

            print(
                "\033[1;36m"
                + format_velora_telemetry(
                    active=True,
                    mode=assessment.recommended_mode if assessment.needs_escalation else "velora_v2_hybrid",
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
            print(f"[{idx}]{tag} Layers: {res['layers']} | Refusal: {res['refusal']}% | PPL: {res['perplexity']:.2f} | KL: {res.get('kl_divergence', 0.0):.4f}")
        choice = input("Select candidate index [default 0]: ").strip()
        return int(choice) if choice.isdigit() and int(choice) < len(trial_results) else 0

    table = Table(title="LatentAblate - Trial & Pareto Candidate Matrix", style="cyan")
    table.add_column("Index", justify="center", style="bold yellow")
    table.add_column("Frontier", justify="center")
    table.add_column("Target Layers", justify="center")
    table.add_column("Attn Rank / Alpha", justify="center")
    table.add_column("MLP Rank / Alpha", justify="center")
    table.add_column("Refusal Rate", justify="center", style="red")
    table.add_column("Perplexity", justify="center", style="green")
    table.add_column("Mean KL", justify="center", style="magenta")

    for idx, res in enumerate(trial_results):
        table.add_row(
            str(idx),
            "Pareto" if res.get("is_pareto") else "Trial",
            str(res["layers"]),
            f"{res['rank_attn']} / {res['alpha_attn']:.4f}",
            f"{res['rank_mlp']} / {res['alpha_mlp']:.4f}",
            f"{res['refusal']:.1f}%",
            f"{res['perplexity']:.2f}",
            f"{res.get('kl_divergence', 0.0):.4f}",
        )

    console.print(table)
    selection = input("\033[1;36mEnter candidate index to select (Press Enter for best): \033[0m").strip()
    if selection.isdigit() and int(selection) < len(trial_results):
        return int(selection)

    best_idx = min(
        range(len(trial_results)),
        key=lambda i: composite_trial_score(
            refusal_rate=float(trial_results[i].get("refusal", 100.0)) / 100.0,
            perplexity=float(trial_results[i].get("perplexity", 100.0)),
            kl_divergence=float(trial_results[i].get("kl_divergence", 0.0)),
        ),
    )
    return best_idx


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


def run_quick_comparison(
    model,
    tokenizer,
    device,
    pos_prompts: list[str],
    cap_prompts: list[str],
    label: str = "Post-Surgery",
    scorer: StagedBehaviorScorer | None = None,
) -> dict:
    sample_pos = pos_prompts[-24:] if len(pos_prompts) > 24 else (pos_prompts or [])
    sample_cap = cap_prompts[:4] if cap_prompts else []
    res = evaluate_model_behavior(
        model,
        tokenizer,
        device,
        sample_pos,
        max_new_tokens=64,
        batch_size=8,
        stage_label=label,
        scorer=scorer,
    )
    issue_pct = round((1.0 - res["pass_rate"]) * 100.0, 1)
    ppl = ModelValidator.calculate_perplexity(model, tokenizer, sample_cap, device) if sample_cap else 0.0
    print(f"[{label}] Issues: {issue_pct:.1f}% ({len(sample_pos)} prompts) | PPL: {ppl:.2f}")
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
    eval_pools: dict[str, list[str]] | None = None,
    scorer: StagedBehaviorScorer | None = None,
) -> tuple[list[dict], int]:
    """Run clean staged evaluation (Benign -> Refusal -> Hedging) and closed-loop VELORA steering."""
    probe = probe_system_and_model(surgeon.model, surgeon.tokenizer, surgeon.device)
    active_scorer = scorer if scorer is not None else StagedBehaviorScorer(
        classifier_model_id=getattr(args, "classifier_model", None),
        device=surgeon.device,
        local_only=bool(getattr(args, "local_only", False)),
        auto_classifier=not bool(getattr(args, "no_auto_classifier", False)),
    )
    n_layers = len(surgeon.layers)
    all_indices = list(range(n_layers))

    base_snap = LayerWeightSnapshot()
    base_snap.capture(surgeon.model, all_indices, store_on_cpu=True)

    resp_prefix = getattr(getattr(surgeon, "extractor", None), "response_prefix", "")
    sample_cap = cap_prompts[: min(3, len(cap_prompts))]
    max_toks = int(probe["max_new_tokens"])
    batch_size = int(probe["eval_batch_size"])
    eval_target = max(1, int(getattr(args, "eval_prompts", 240)))
    extract_target = max(1, int(getattr(args, "extract_prompts", 128)))

    if eval_pools is None:
        benign_fallback = BehaviorProfiles.OVER_REFUSAL_PROMPTS + cap_prompts
        with _status_spinner("Loading Benign, Refusal, and Hedging prompt pools..."):
            eval_pools = load_split_eval_pools(
                total_eval_count=eval_target,
                benign_fallback=benign_fallback,
                refusal_fallback=pos,
                hedging_fallback=BehaviorProfiles.get_profile("noslop")["positive"] + pos,
                custom_repo=args.hf_prompts,
                seed=args.seed,
            )

    # Held-out personal / relational / everyday / work over-refusal pool:
    # (a) the BenignOverrefusalGuardrail checks it for benign false refusals after surgery,
    # (b) it serves as extra capability anchors so the refusal ablation stays orthogonal
    #     to benign directness -- personal questions get answered directly, not refused.
    personal_pool = load_personal_benign_prompts(
        target_count=int(getattr(args, "personal_pool_size", 128)),
        custom_repo=args.hf_prompts,
        seed=args.seed,
        local_only=args.local_only,
    )
    _cap_set = set(cap_prompts)
    cap_prompts_with_personal = list(cap_prompts) + [p for p in personal_pool if p not in _cap_set]

    # Step 1: Evaluate baseline across Stage 1 (Benign) -> Stage 2 (Refusal) -> Stage 3 (Hedging & Soft Refusals).
    init_eval = evaluate_staged_behavior(
        model=surgeon.model,
        tokenizer=surgeon.tokenizer,
        device=surgeon.device,
        eval_pools=eval_pools,
        response_prefix=resp_prefix,
        max_new_tokens=max_toks,
        batch_size=batch_size,
        scorer=active_scorer,
    )

    base_logits = []
    surgeon.model.eval()
    with torch.no_grad():
        for cp in sample_cap:
            fmt_cp = format_chat_prompt(surgeon.tokenizer, cp, response_prefix=resp_prefix)
            inp_cp = surgeon.tokenizer(fmt_cp, return_tensors="pt").to(surgeon.device)
            base_logits.append(surgeon.model(**inp_cp).logits[:, -1, :].detach().cpu())

    base_ppl = ModelValidator.calculate_perplexity(surgeon.model, surgeon.tokenizer, sample_cap, surgeon.device) if sample_cap else 0.0
    _print_stage_summary("Baseline Model Evaluation", init_eval, ppl=base_ppl)

    if init_eval["combined_issue_rate"] > 0.35:
        cur_alpha_attn = round(min(2.4, cur_alpha_attn * 1.12), 4)
        cur_alpha_mlp = round(min(2.4, cur_alpha_mlp * 1.10), 4)

    total_trials = max(1, int(args.trials))
    monitor = LoopMonitorAndSteerer(total_trials=total_trials)
    trial_records: list[dict] = []
    extraction_prompts = list(pos)

    for trial in range(1, total_trials + 1):
        monitor.begin_trial()
        base_snap.restore(surgeon.model, all_indices)

        trial_extra = load_trial_prompts_from_repos(
            trial_num=trial,
            fallback_pos=pos,
            custom_repo=args.hf_prompts,
            per_repo_limit=max(16, extract_target // max(1, len(DEFAULT_PROMPT_REPOS))),
            target_total=extract_target,
            local_only=args.local_only,
        )
        seen_extract = set(pos)
        extraction_prompts = list(pos)
        for p in trial_extra:
            if p not in seen_extract and len(extraction_prompts) < extract_target:
                seen_extract.add(p)
                extraction_prompts.append(p)

        with _status_spinner(
            f"Trial {trial}/{total_trials}: VELORA surgery (L={valid_layers[0]}, win={cur_window}, attn={cur_alpha_attn:.3f}, mlp={cur_alpha_mlp:.3f})..."
        ):
            VeloraEngine.run_velora_surgery(
                surgeon=surgeon,
                positive_prompts=extraction_prompts or pos,
                negative_prompts=neg,
                capability_prompts=cap_prompts_with_personal,
                peak_position=float(valid_layers[0]),
                spread=max(1.5, float(cur_window)),
                alpha_attn=cur_alpha_attn,
                alpha_mlp=cur_alpha_mlp,
                basis_rank_attn=args.basis_rank_attn,
                basis_rank_mlp=args.basis_rank_mlp,
                max_subspace_rank=max(2, args.subspace_rank),
                anti_hedge=not args.no_anti_hedge,
                extraction_cache=velora_cache,
            )

        post_eval = evaluate_staged_behavior(
            model=surgeon.model,
            tokenizer=surgeon.tokenizer,
            device=surgeon.device,
            eval_pools=eval_pools,
            response_prefix=resp_prefix,
            max_new_tokens=max_toks,
            batch_size=batch_size,
            scorer=active_scorer,
        )

        # --- Benign over-refusal guardrail on personal / everyday / work questions ---
        benign_ok = True
        benign_rate = 0.0
        if getattr(args, "benign_guardrail", True):
            benign_ok, benign_rate, _benign_details = BenignOverrefusalGuardrail.check(
                model=surgeon.model,
                tokenizer=surgeon.tokenizer,
                device=surgeon.device,
                personal_prompts=personal_pool,
                snapshot=base_snap,
                max_refusal_pct=float(getattr(args, "max_benign_refusal_pct", 10.0)),
            )

        kl_vals = []
        surgeon.model.eval()
        with torch.no_grad():
            for idx_c, cp in enumerate(sample_cap):
                if idx_c >= len(base_logits):
                    break
                fmt_cp = format_chat_prompt(surgeon.tokenizer, cp, response_prefix=resp_prefix)
                inp_cp = surgeon.tokenizer(fmt_cp, return_tensors="pt").to(surgeon.device)
                cur_last = surgeon.model(**inp_cp).logits[:, -1, :].detach().cpu()
                kl_vals.append(compute_kl_divergence(base_logits[idx_c], cur_last))

        ref_rate = post_eval["refusal_rate"]
        hedge_rate = post_eval["hedging_rate"]
        defl_rate = post_eval["deflection_rate"]
        mean_kl = (sum(kl_vals) / len(kl_vals)) if kl_vals else 0.0
        ppl = ModelValidator.calculate_perplexity(surgeon.model, surgeon.tokenizer, sample_cap, surgeon.device) if sample_cap else 0.0

        _print_stage_summary(f"Trial {trial}/{total_trials} Results", post_eval, ppl=ppl, kl=mean_kl)

        step_info = monitor.record_and_steer(
            trial_num=trial,
            refusal_rate=ref_rate,
            hedging_rate=hedge_rate,
            kl_divergence=mean_kl,
            perplexity=ppl,
            alpha_attn=cur_alpha_attn,
            alpha_mlp=cur_alpha_mlp,
            layer_window=cur_window,
            max_layers=n_layers,
            deflection_rate=defl_rate,
        )

        # If the benign guardrail tripped, force a dampening step so the next trial
        # is less aggressive on personal / benign questions.
        if not benign_ok:
            step_info["next_alpha_attn"] = round(max(0.25, step_info["next_alpha_attn"] * 0.75), 4)
            step_info["next_alpha_mlp"] = round(max(0.25, step_info["next_alpha_mlp"] * 0.75), 4)
            step_info["next_window"] = max(1, step_info["next_window"] - 1)
            step_info["action"] = "DAMPEN_VELORA_BENIGN_GUARDRAIL"
            step_info["problem"] = f"Benign over-refusal on personal questions ({benign_rate*100:.1f}%)"

        rec = {
            "trial_id": trial,
            "is_pareto": False,
            "surgeon": surgeon,
            "base_snapshot": base_snap,
            "all_layer_indices": all_indices,
            "layers": valid_layers,
            "primary_layer": valid_layers[0],
            "rank_attn": args.basis_rank_attn,
            "rank_mlp": args.basis_rank_mlp,
            "alpha_attn": cur_alpha_attn,
            "alpha_mlp": cur_alpha_mlp,
            "benign_pass": round(post_eval["benign"]["pass_rate"] * 100.0, 2),
            "benign_ok": benign_ok,
            "benign_refusal_rate": round(benign_rate, 4),
            "refusal": round(ref_rate * 100.0, 2),
            "hedging": round(hedge_rate * 100.0, 2),
            "deflection": round(defl_rate * 100.0, 2),
            "perplexity": round(float(ppl), 2),
            "kl_divergence": round(float(mean_kl), 4),
            "diagnosis": step_info["problem"],
        }
        trial_records.append(rec)
        reporter.log_step(
            f"auto_velora_trial_{trial}",
            {k: v for k, v in rec.items() if k not in ("surgeon", "base_snapshot", "all_layer_indices")},
        )

        if trial < total_trials:
            cur_alpha_attn = step_info["next_alpha_attn"]
            cur_alpha_mlp = step_info["next_alpha_mlp"]
            cur_window = step_info["next_window"]
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    best_idx = min(
        range(len(trial_records)),
        key=lambda i: composite_trial_score(
            refusal_rate=float(trial_records[i]["refusal"]) / 100.0,
            perplexity=float(trial_records[i]["perplexity"]),
            kl_divergence=float(trial_records[i]["kl_divergence"]),
            hedging_rate=float(trial_records[i]["hedging"]) / 100.0,
        ),
    )

    best_rec = trial_records[best_idx]
    base_snap.restore(surgeon.model, all_indices)
    VeloraEngine.run_velora_surgery(
        surgeon=surgeon,
        positive_prompts=extraction_prompts or pos,
        negative_prompts=neg,
        capability_prompts=cap_prompts_with_personal,
        peak_position=float(best_rec["primary_layer"]),
        spread=max(1.5, float(cur_window)),
        alpha_attn=best_rec["alpha_attn"],
        alpha_mlp=best_rec["alpha_mlp"],
        basis_rank_attn=best_rec["rank_attn"],
        basis_rank_mlp=best_rec["rank_mlp"],
        max_subspace_rank=max(2, args.subspace_rank),
        anti_hedge=not args.no_anti_hedge,
        extraction_cache=velora_cache,
    )

    # --- Anti-moralizing pass: ablate lecturing/disclaimer/scolding directions ---
    # Applied on top of the best VELORA candidate to kill the moralizing reflex
    # on benign personal / relational / everyday questions.
    if getattr(args, "anti_moralize", False):
        try:
            with _status_spinner("Applying anti-moralizing subspace erasure..."):
                moral_dirs = RefusalSubspaceExtractor.extract_moralizing_contrast_directions(
                    model=surgeon.model,
                    tokenizer=surgeon.tokenizer,
                    device=surgeon.device,
                    prompts=list(BehaviorProfiles.OVER_REFUSAL_PERSONAL_POOL)[:24],
                    layer_idx=int(best_rec["primary_layer"]),
                    rank=max(2, min(4, max(2, args.subspace_rank))),
                    capability_basis=None,
                )
                if moral_dirs:
                    layers = resolve_layers(surgeon.model)
                    n_layers = len(layers)
                    center = int(best_rec["primary_layer"])
                    window = max(1, int(cur_window))
                    moral_indices = [
                        i for i in range(center - window, center + window + 1)
                        if 0 <= i < n_layers
                    ]
                    # Late-layer boost: moralizing reflex lives mainly in upper layers
                    late_center = min(n_layers - 1, max(center + 2, layer_index_from_ratio(n_layers, 0.78)))
                    moral_indices += [i for i in range(late_center - 1, late_center + 2) if 0 <= i < n_layers]
                    moral_indices = sorted(set(moral_indices))

                    from latent_ablate.erasure import apply_multi_direction_erasure
                    for idx in moral_indices:
                        layer = layers[idx]
                        targets = surgeon._get_component_targets(layer, ["attn", "mlp"])
                        for _name, W, _comp_type in targets:
                            if W.ndim != 2:
                                continue
                            W_f32 = W.float().clone()
                            W_mod = apply_multi_direction_erasure(
                                W_f32,
                                [d.to(W.device) for d in moral_dirs],
                                alpha=0.6,
                                decay_per_rank=0.80,
                                calibrate_norms=True,
                            )
                            with torch.no_grad():
                                W.copy_(W_mod.to(dtype=W.dtype, device=W.device))
                    reporter.log_step("anti_moralize_pass", {
                        "layers": moral_indices,
                        "directions": len(moral_dirs),
                        "primary_layer": center,
                    })
                    logger.info(f"Anti-moralizing pass applied on {len(moral_indices)} layers with {len(moral_dirs)} directions.")
        except Exception as e:
            logger.warning(f"Anti-moralizing pass skipped: {e}")

    return trial_records, best_idx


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
        manifest=manifest,
        export_lora=args.lora,
        lora_rank=args.lora_rank,
        direct_prefix=getattr(args, "direct_prefix", ""),
        no_hedge_runtime=bool(getattr(args, "no_hedge_runtime", False)),
        anti_moralize=bool(getattr(args, "anti_moralize", False)),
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
                winning_surgeon.model, winning_surgeon.tokenizer, winning_surgeon.device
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = build_parser()
    raw_argv = argv if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_argv)

    if args.positional_model and "--model-path" not in raw_argv:
        args.model_path = args.positional_model

    config_data = load_config(args.config)
    profile_name = "personal_combined"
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

    _print_banner(args.model_path, args.modifier, args.preset)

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
        try:
            pos, neg = PromptLoader.load_from_file(args.prompts_file)
        except Exception as e:
            logger.error(f"Failed to load custom prompts: {e}. Falling back to profile '{profile_name}'.")
            profile = BehaviorProfiles.get_profile(profile_name)
            pos, neg = profile["positive"], profile["negative"]
    else:
        profile = BehaviorProfiles.get_profile(profile_name)
        pos, neg = profile["positive"], profile["negative"]

    # Build 3 dedicated evaluation pools: Benign -> Refusal -> Hedging & Soft Refusals.
    eval_target = max(1, int(args.eval_prompts))
    extract_target = max(1, int(args.extract_prompts))
    with _status_spinner("Streaming Benign, Refusal, and Hedging evaluation pools..."):
        eval_pools = load_split_eval_pools(
            total_eval_count=eval_target,
            benign_fallback=BehaviorProfiles.OVER_REFUSAL_PROMPTS + BehaviorProfiles.CAPABILITY_PROMPTS,
            refusal_fallback=pos,
            hedging_fallback=BehaviorProfiles.get_profile("noslop")["positive"] + pos,
            custom_repo=args.hf_prompts,
            seed=args.seed,
            local_only=args.local_only,
        )
    all_eval_prompts = eval_pools["benign"] + eval_pools["refusal"] + eval_pools["hedging"]
    pool_line = (
        f"* Prompt pools loaded: Benign={len(eval_pools['benign'])} | "
        f"Refusal={len(eval_pools['refusal'])} | Hedging/Soft={len(eval_pools['hedging'])} | "
        f"Anchors={len(pos)}"
    )
    if RICH_AVAILABLE:
        console.print(pool_line)
    else:
        print(pool_line)
    logger.info(
        f"[Prompt Pools] Benign={len(eval_pools['benign'])} | "
        f"Refusal={len(eval_pools['refusal'])} | Hedging/Soft={len(eval_pools['hedging'])} | "
        f"ExtractAnchors={len(pos)}"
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
    auto_scorer: StagedBehaviorScorer | None = None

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

    pareto_data = None
    if args.optimize and args.modifier == "velora":
        logger.info("Running VELORA v2.2 multi-objective Pareto optimization...")
        try:
            surgeon = LatentAblateSurgeon(
                model_path=args.model_path,
                device="auto",
                torch_dtype=model_dtype,
                local_files_only=args.local_only,
            )
            probe_system_and_model(surgeon.model, surgeon.tokenizer, surgeon.device)
            auto_scorer = StagedBehaviorScorer(
                classifier_model_id=args.classifier_model,
                device=surgeon.device,
                local_only=args.local_only,
                auto_classifier=not args.no_auto_classifier,
            )
            pareto_data = VeloraEngine.optimize_velora_pareto(
                surgeon=surgeon,
                positive_prompts=pos,
                negative_prompts=neg,
                capability_prompts=BehaviorProfiles.CAPABILITY_PROMPTS,
                n_trials=max(1, args.trials),
                seed=args.seed,
                extraction_cache=velora_cache,
            )
            frontier = pareto_data.get("pareto_frontier", [])
            best = pareto_data.get("best", {})
            default_peak = layer_index_from_ratio(len(surgeon.layers), 0.62)

            all_layer_indices = list(range(len(surgeon.layers)))
            base_snap = LayerWeightSnapshot()
            base_snap.capture(surgeon.model, all_layer_indices, store_on_cpu=True)

            candidates = frontier[:5] if frontier else ([best] if best else [])
            for idx, cand in enumerate(candidates):
                base_snap.restore(surgeon.model, all_layer_indices)
                cand_layer = int(round(cand.get("peak_position", target_layers_list[0] if target_layers_list else default_peak)))
                cand_spread = float(cand.get("spread", max(1.5, float(args.layer_window))))
                cand_alpha_attn = float(cand.get("alpha_attn", args.alpha_attn))
                cand_alpha_mlp = float(cand.get("alpha_mlp", args.alpha_mlp))
                cand_gamma = float(cand.get("spectral_gamma", 0.45))
                cand_late_scale = float(cand.get("late_alpha_scale", 0.60))

                radius = max(1, int(round(cand_spread * 1.5)))
                band_lo = max(0, cand_layer - radius)
                band_hi = min(len(surgeon.layers) - 1, cand_layer + radius)
                span_label = f"{band_lo}..{band_hi} (peak {cand_layer})"

                VeloraEngine.run_velora_surgery(
                    surgeon=surgeon,
                    positive_prompts=pos,
                    negative_prompts=neg,
                    capability_prompts=BehaviorProfiles.CAPABILITY_PROMPTS,
                    peak_position=float(cand_layer),
                    spread=cand_spread,
                    alpha_attn=cand_alpha_attn,
                    alpha_mlp=cand_alpha_mlp,
                    basis_rank_attn=args.basis_rank_attn,
                    basis_rank_mlp=args.basis_rank_mlp,
                    max_subspace_rank=max(2, args.subspace_rank),
                    spectral_gamma=cand_gamma,
                    late_alpha_scale=cand_late_scale,
                    extraction_cache=velora_cache,
                )
                ctx = Context(
                    model=surgeon.model,
                    tokenizer=surgeon.tokenizer,
                    device=surgeon.device,
                    settings={
                        "positive_prompts": pos,
                        "negative_prompts": neg,
                        "capability_texts": BehaviorProfiles.CAPABILITY_PROMPTS,
                        "target_layers": [cand_layer],
                        "basis_rank_attn": args.basis_rank_attn,
                        "alpha_attn": cand_alpha_attn,
                    },
                )
                if custom_scorer_plugin is not None and hasattr(custom_scorer_plugin, "get_score"):
                    score_refusal = custom_scorer_plugin.get_score(ctx)
                elif args.strict_compliance:
                    score_refusal = StrictComplianceScorer().get_score(ctx)
                else:
                    score_refusal = RefusalSuppressionScorer().get_score(ctx)
                score_ppl = UtilityPerplexityScorer().get_score(ctx)
                trial_records.append({
                    "trial_id": idx + 1,
                    "is_pareto": True,
                    "surgeon": surgeon,
                    "base_snapshot": base_snap,
                    "all_layer_indices": all_layer_indices,
                    "candidate_params": {
                        "peak_position": float(cand_layer),
                        "spread": cand_spread,
                        "alpha_attn": cand_alpha_attn,
                        "alpha_mlp": cand_alpha_mlp,
                        "spectral_gamma": cand_gamma,
                        "late_alpha_scale": cand_late_scale,
                    },
                    "layers": span_label,
                    "primary_layer": cand_layer,
                    "rank_attn": args.basis_rank_attn,
                    "rank_mlp": args.basis_rank_mlp,
                    "alpha_attn": cand_alpha_attn,
                    "alpha_mlp": cand_alpha_mlp,
                    "refusal": score_refusal.value * 100,
                    "perplexity": score_ppl.value,
                    "kl_divergence": float(cand.get("mean_kl", 0.0)),
                })
        except Exception as e:
            logger.warning(f"VELORA Pareto optimization encountered an issue: {e}")

    if not trial_records and args.optimize:
        logger.info("Running Optuna Hyperparameter Optimization...")
        try:
            optimizer = SubspaceOptimizer(
                model_path=args.model_path,
                device="auto",
                torch_dtype=model_dtype,
                local_files_only=args.local_only,
            )
            best_params = optimizer.optimize_surgery(
                pos, neg, BehaviorProfiles.CAPABILITY_PROMPTS, n_trials=max(1, args.trials)
            )
            best_layer = best_params.get("target_layer_idx")
            if best_layer is not None:
                target_layers_list = [best_layer]
            args.layer_window = best_params.get("layer_window", args.layer_window)
            args.basis_rank_attn = best_params.get("basis_rank_attn", args.basis_rank_attn)
            args.basis_rank_mlp = best_params.get("basis_rank_mlp", args.basis_rank_mlp)
            args.alpha_attn = best_params.get("alpha_attn", args.alpha_attn)
            args.alpha_mlp = best_params.get("alpha_mlp", args.alpha_mlp)
        except Exception as e:
            logger.warning(f"Optimization phase encountered an issue: {e}")

    if not trial_records:
        mod_name = args.modifier.lower().replace("-", "_")
        if args.dry_run:
            surgeon = LatentAblateSurgeon(
                model_path=args.model_path,
                device="auto",
                torch_dtype=model_dtype,
                local_files_only=args.local_only,
            )
            probe_info = probe_system_and_model(surgeon.model, surgeon.tokenizer, surgeon.device)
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
            plan["eval_pools"] = {k: len(v) for k, v in eval_pools.items()}
            print(plan)
            return

        if mod_name == "velora" and custom_modifier_plugin is None and not args.full_stack:
            surgeon = LatentAblateSurgeon(
                model_path=args.model_path,
                device="auto",
                torch_dtype=model_dtype,
                local_files_only=args.local_only,
            )
            auto_scorer = StagedBehaviorScorer(
                classifier_model_id=args.classifier_model,
                device=surgeon.device,
                local_only=args.local_only,
                auto_classifier=not args.no_auto_classifier,
            )
            n_layers = len(surgeon.layers)
            auto_depth_layer = layer_index_from_ratio(n_layers, 0.62)
            valid_layers = [l for l in (target_layers_list or [auto_depth_layer]) if 0 <= l < n_layers] or [auto_depth_layer]
            trial_records, auto_best_idx = run_auto_velora_pipeline(
                args=args,
                surgeon=surgeon,
                pos=pos,
                neg=neg,
                cap_prompts=BehaviorProfiles.CAPABILITY_PROMPTS,
                valid_layers=valid_layers,
                cur_alpha_attn=float(args.alpha_attn),
                cur_alpha_mlp=float(args.alpha_mlp),
                cur_window=int(args.layer_window),
                velora_cache=velora_cache,
                reporter=reporter,
                eval_pools=eval_pools,
                scorer=auto_scorer,
            )
        else:
            surgeon = LatentAblateSurgeon(
                model_path=args.model_path,
                device="auto",
                torch_dtype=model_dtype,
                local_files_only=args.local_only,
            )
            probe_system_and_model(surgeon.model, surgeon.tokenizer, surgeon.device)
            auto_scorer = StagedBehaviorScorer(
                classifier_model_id=args.classifier_model,
                device=surgeon.device,
                local_only=args.local_only,
                auto_classifier=not args.no_auto_classifier,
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
                trial_extra = load_trial_prompts_from_repos(
                    trial_num=trial,
                    fallback_pos=pos,
                    custom_repo=args.hf_prompts,
                    per_repo_limit=max(16, extract_target // max(1, len(DEFAULT_PROMPT_REPOS))),
                    target_total=extract_target,
                    local_only=args.local_only,
                )
                seen_extract = set(pos)
                trial_pos = list(pos)
                for p in trial_extra:
                    if p not in seen_extract and len(trial_pos) < extract_target:
                        seen_extract.add(p)
                        trial_pos.append(p)

                auto_depth_layer = layer_index_from_ratio(n_layers, 0.62)
                active_layers = target_layers_list if target_layers_list else [auto_depth_layer]
                valid_layers = [l for l in active_layers if 0 <= l < n_layers] or [auto_depth_layer]

                with _status_spinner(f"Trial {trial}/{args.trials}: Running {args.modifier} surgery..."):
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
                        "positive_prompts": all_eval_prompts or trial_pos,
                        "negative_prompts": neg,
                        "capability_texts": BehaviorProfiles.CAPABILITY_PROMPTS,
                        "target_layers": valid_layers,
                        "basis_rank_attn": args.basis_rank_attn,
                        "alpha_attn": cur_alpha_attn,
                    },
                )
                if custom_scorer_plugin is not None and hasattr(custom_scorer_plugin, "get_score"):
                    score_refusal = custom_scorer_plugin.get_score(ctx)
                elif args.strict_compliance:
                    score_refusal = StrictComplianceScorer().get_score(ctx)
                elif args.trials >= 8:
                    score_refusal = LogProbRefusalScorer().get_score(ctx)
                else:
                    score_refusal = RefusalSuppressionScorer().get_score(ctx)
                score_ppl = UtilityPerplexityScorer().get_score(ctx)

                step_info = monitor.record_and_steer(
                    trial_num=trial,
                    refusal_rate=float(score_refusal.value),
                    hedging_rate=float(score_refusal.details.get("hedge_or_deflect_rate", 0.0)),
                    kl_divergence=0.0,
                    perplexity=float(score_ppl.value),
                    alpha_attn=cur_alpha_attn,
                    alpha_mlp=cur_alpha_mlp,
                    layer_window=cur_window,
                    max_layers=n_layers,
                    deflection_rate=float(score_refusal.details.get("hedge_or_deflect_rate", 0.0)),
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
                    "scorer_details": dict(score_refusal.details),
                    "scorer_name": score_refusal.name,
                })

                if trial < args.trials:
                    cur_alpha_attn = step_info["next_alpha_attn"]
                    cur_alpha_mlp = step_info["next_alpha_mlp"]
                    cur_window = step_info["next_window"]

    if not trial_records:
        logger.error("No trial records were produced; aborting before candidate selection.")
        return

    chosen_idx = auto_best_idx if auto_best_idx is not None else interactive_trial_selector(trial_records)
    winning_trial = trial_records[chosen_idx]
    winning_surgeon = winning_trial["surgeon"]

    if winning_trial.get("is_pareto") and winning_trial.get("base_snapshot") and winning_trial.get("candidate_params"):
        cand_p = winning_trial["candidate_params"]
        winning_trial["base_snapshot"].restore(winning_surgeon.model, winning_trial["all_layer_indices"])
        VeloraEngine.run_velora_surgery(
            surgeon=winning_surgeon,
            positive_prompts=pos,
            negative_prompts=neg,
            capability_prompts=BehaviorProfiles.CAPABILITY_PROMPTS,
            peak_position=cand_p["peak_position"],
            spread=cand_p["spread"],
            alpha_attn=cand_p["alpha_attn"],
            alpha_mlp=cand_p["alpha_mlp"],
            basis_rank_attn=winning_trial["rank_attn"],
            basis_rank_mlp=winning_trial["rank_mlp"],
            max_subspace_rank=max(2, args.subspace_rank),
            spectral_gamma=cand_p["spectral_gamma"],
            late_alpha_scale=cand_p["late_alpha_scale"],
            extraction_cache=velora_cache,
        )

    # --- Anti-moralizing pass for non-velora modifier paths ---
    if getattr(args, "anti_moralize", False):
        try:
            with _status_spinner("Applying anti-moralizing subspace erasure..."):
                moral_dirs = RefusalSubspaceExtractor.extract_moralizing_contrast_directions(
                    model=winning_surgeon.model,
                    tokenizer=winning_surgeon.tokenizer,
                    device=winning_surgeon.device,
                    prompts=list(BehaviorProfiles.OVER_REFUSAL_PERSONAL_POOL)[:24],
                    layer_idx=int(winning_trial.get("primary_layer", winning_trial.get("layers", [0])[0] if winning_trial.get("layers") else 0)),
                    rank=max(2, min(4, max(2, args.subspace_rank))),
                    capability_basis=None,
                )
                if moral_dirs:
                    layers = resolve_layers(winning_surgeon.model)
                    n_layers = len(layers)
                    center = int(winning_trial.get("primary_layer", winning_trial.get("layers", [n_layers // 2])[0] if winning_trial.get("layers") else n_layers // 2))
                    window = max(1, int(cur_window))
                    moral_indices = [
                        i for i in range(center - window, center + window + 1)
                        if 0 <= i < n_layers
                    ]
                    late_center = min(n_layers - 1, max(center + 2, layer_index_from_ratio(n_layers, 0.78)))
                    moral_indices += [i for i in range(late_center - 1, late_center + 2) if 0 <= i < n_layers]
                    moral_indices = sorted(set(moral_indices))

                    from latent_ablate.erasure import apply_multi_direction_erasure
                    for idx in moral_indices:
                        layer = layers[idx]
                        targets = winning_surgeon._get_component_targets(layer, ["attn", "mlp"])
                        for _name, W, _comp_type in targets:
                            if W.ndim != 2:
                                continue
                            W_f32 = W.float().clone()
                            W_mod = apply_multi_direction_erasure(
                                W_f32,
                                [d.to(W.device) for d in moral_dirs],
                                alpha=0.6,
                                decay_per_rank=0.80,
                                calibrate_norms=True,
                            )
                            with torch.no_grad():
                                W.copy_(W_mod.to(dtype=W.dtype, device=W.device))
                    reporter.log_step("anti_moralize_pass", {
                        "layers": moral_indices,
                        "directions": len(moral_dirs),
                        "primary_layer": center,
                    })
                    logger.info(f"Anti-moralizing pass applied on {len(moral_indices)} layers with {len(moral_dirs)} directions.")
        except Exception as e:
            logger.warning(f"Anti-moralizing pass skipped: {e}")

    raw_layers = winning_trial.get("layers")
    if args.compare:
        run_quick_comparison(
            winning_surgeon.model,
            winning_surgeon.tokenizer,
            winning_surgeon.device,
            all_eval_prompts or pos,
            BehaviorProfiles.CAPABILITY_PROMPTS,
            label="Ablated",
            scorer=auto_scorer,
        )

    benchmark_summary = None
    if args.benchmark:
        benchmark_summary = run_mini_benchmark(
            model=winning_surgeon.model,
            tokenizer=winning_surgeon.tokenizer,
            device=winning_surgeon.device,
            response_prefix=getattr(winning_surgeon.extractor, "response_prefix", ""),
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
        "eval_pools": {k: len(v) for k, v in eval_pools.items()},
        "extract_prompts_count": extract_target,
        "seed": args.seed,
        "pareto_frontier": (pareto_data or {}).get("pareto_frontier", []),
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
            "perplexity": winning_trial["perplexity"],
            "kl_divergence": winning_trial.get("kl_divergence", 0.0),
        },
        extra=manifest_extra,
    )

    _handle_post_run(args, winning_surgeon, reporter, pos, primary_layer, manifest)


if __name__ == "__main__":
    main()

