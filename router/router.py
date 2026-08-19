"""
Local LLM Transmission — Router module.

Classifies a prompt, selects the best local model for the task, and invokes
llama.cpp with the correct parameters. Quality-first: defaults to the model
that produces the best answer per our benchmark data, with an optional
fast mode for interactive use.

Benchmark source: jetson-llm-benchmark (20 models, 10 categories, 2026-08-18)
Hardware: NVIDIA Jetson Nano 8GB, llama.cpp CUDA build
"""

import subprocess
import shlex
import os
import re
import time
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from router.classifier import PromptClassifier


# ── Model runtime configuration ──────────────────────────────────────────────

@dataclass
class ModelConfig:
    """Runtime parameters for a specific model."""
    model_key: str          # e.g. "deepseek-r1-qwen-1.5b"
    display: str            # e.g. "DeepSeek R1 1.5B"
    gguf_path: str          # filename under ~/models/bench-gguf/
    quality: int            # benchmark quality score (1-10)
    speed: float            # benchmark gen speed (tok/s)
    size_gb: float          # model file size in GB
    thinking: bool = False  # requires --jinja + higher token limit
    ctx: int = 4096         # context window
    max_tokens: int = 2000  # generation limit
    temp: float = 0.3       # temperature
    extra_flags: list = field(default_factory=list)

    @property
    def full_path(self) -> str:
        return os.path.expanduser(f"~/models/bench-gguf/{self.gguf_path}")

    @property
    def qs(self) -> float:
        """Quality-Speed metric: (quality * speed) / 10"""
        return round((self.quality * self.speed) / 10, 1)


# ── Router ───────────────────────────────────────────────────────────────────

class LocalLLMRouter:
    """
    Routes prompts to the best local LLM based on benchmark data.

    Modes:
        quality  — best answer quality (default). Uses the highest-scoring
                   model for the detected category. May be slow (5-10 tok/s
                   for DeepSeek R1 models) but produces the best results.
        fast     — interactive mode. Uses the fastest model that still
                   scores Q >= 7 for the category. 20-38 tok/s.
        auto     — smart mode. Uses quality for complex tasks (math, proofs,
                   clinical writing, C/Python code) and fast for simpler ones
                   (general code, HTML, poetry). Best balance.

    The end goal: keep cloud token use to a minimum by handling as many
    tasks as possible on the free local Jetson LLM.
    """

    # Default llama.cpp binary path
    LLAMA_CLI = os.path.expanduser("~/llama.cpp/build/bin/llama-cli")

    # Common flags for all models
    BASE_FLAGS = ["-ngl", "99", "-fa", "on", "--no-conversation",
                  "--no-display-prompt", "-st"]

    def __init__(self, mode="quality", routing_table_path=None,
                 llama_cli_path=None, model_dir=None):
        self.mode = mode
        self.classifier = PromptClassifier(routing_table_path)
        self.routing_table = self.classifier.table

        if llama_cli_path:
            self.LLAMA_CLI = llama_cli_path
        self.model_dir = model_dir or os.path.expanduser("~/models/bench-gguf")

        # Build ModelConfig objects from routing table
        self._model_configs = {}
        self._build_model_configs()

    def _build_model_configs(self):
        """Build ModelConfig objects for each model in the routing table."""
        seen = {}  # model_key -> ModelConfig (avoid duplicates)

        for cat_id, cat in self.routing_table["categories"].items():
            for tier in ["fast", "quality", "trivial"]:
                if tier not in cat:
                    continue
                m = cat[tier]
                key = m["model"]
                if key in seen:
                    continue

                thinking = m.get("thinking", False)
                ctx = 2048 if thinking and m.get("size_gb", 0) > 2.0 else 4096
                max_tokens = 4000 if thinking else 2000
                extra = ["--jinja"] if thinking else []

                cfg = ModelConfig(
                    model_key=key,
                    display=m["display"],
                    gguf_path=m["path"],
                    quality=m["quality"],
                    speed=m["speed"],
                    size_gb=m["size_gb"],
                    thinking=thinking,
                    ctx=ctx,
                    max_tokens=max_tokens,
                    extra_flags=extra,
                )
                seen[key] = cfg

        self._model_configs = seen

    def get_model_config(self, model_key: str) -> Optional[ModelConfig]:
        return self._model_configs.get(model_key)

    def select_model(self, prompt: str, mode: str = None) -> tuple:
        """
        Classify the prompt and select the best model.

        Returns: (ModelConfig, classification_result, tier_used)
        """
        mode = mode or self.mode
        result = self.classifier.classify(prompt)
        cat_id = result["category"]
        cat = self.routing_table["categories"][cat_id]

        # Select tier based on mode
        if mode == "quality":
            tier = "quality"
        elif mode == "fast":
            tier = "fast"
        elif mode == "mtp":
            # Maximum Throughput Priority: pick the tier with the best
            # Quality-Speed metric: QS = (quality × tok/s) / 10.
            # This auto-switches to whichever model gives the most quality-
            # adjusted tokens per second — usually the fastest model that
            # still produces a good answer.
            best_qs = -1
            tier = "fast"  # fallback
            for t in ("fast", "quality", "trivial"):
                if t not in cat:
                    continue
                m = cat[t]
                qs = (m["quality"] * m["speed"]) / 10
                if qs > best_qs:
                    best_qs = qs
                    tier = t
        elif mode == "auto":
            # Auto: use quality for complex reasoning tasks, fast for others
            complex_categories = {"math_proof", "prose_clinical", "python_code",
                                  "c_system", "basic_retro", "julia_numeric"}
            tier = "quality" if cat_id in complex_categories else "fast"
        else:
            tier = "quality"

        model_info = cat[tier]
        model_key = model_info["model"]
        config = self.get_model_config(model_key)

        return config, result, tier

    def build_command(self, prompt: str, config: ModelConfig) -> list:
        """Build the llama-cli command for a given prompt and model config."""
        cmd = [
            self.LLAMA_CLI,
            "-m", config.full_path,
            "-p", prompt,
            "-n", str(config.max_tokens),
            "-c", str(config.ctx),
            "--temp", str(config.temp),
        ] + self.BASE_FLAGS + config.extra_flags
        return cmd

    def run(self, prompt: str, mode: str = None, timeout: int = 300) -> dict:
        """
        Classify the prompt, select the best model, and run it.

        Returns:
            {
                "model": str,            # model display name
                "model_key": str,        # model key
                "category": str,         # task category
                "confidence": float,     # classification confidence
                "mode": str,             # routing mode used
                "thinking": bool,        # whether model is a thinking model
                "quality": int,          # expected quality (1-10)
                "expected_speed": float, # expected tok/s from benchmark
                "output": str,           # model output text
                "wall_time_s": float,    # actual wall time
                "tokens_generated": int, # estimated token count
                "actual_tps": float,     # actual tok/s
                "cloud_saved": bool,     # True = handled locally, no cloud tokens used
                "command": str,          # the command that was run (for debugging)
            }
        """
        config, result, tier_used = self.select_model(prompt, mode)
        mode_used = mode or self.mode

        cmd = self.build_command(prompt, config)

        # Run llama-cli
        start = time.time()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            wall_time = time.time() - start
            raw_output = proc.stdout
        except subprocess.TimeoutExpired:
            return {
                "model": config.display,
                "model_key": config.model_key,
                "category": result["category"],
                "confidence": result["confidence"],
                "mode": tier_used,
                "error": f"Timed out after {timeout}s",
                "output": "",
                "cloud_saved": False,
            }

        # Strip llama.cpp banner / preamble
        output = self._clean_output(raw_output)

        # Estimate tokens generated (rough: ~4 chars per token)
        tokens = len(output) // 4
        actual_tps = round(tokens / wall_time, 1) if wall_time > 0 else 0

        return {
            "model": config.display,
            "model_key": config.model_key,
            "category": result["category"],
            "category_desc": result["description"],
            "confidence": result["confidence"],
            "matched_keywords": result["matched_keywords"][:5],
            "mode": tier_used,
            "thinking": config.thinking,
            "quality": config.quality,
            "expected_speed": config.speed,
            "actual_tps": actual_tps,
            "output": output,
            "wall_time_s": round(wall_time, 1),
            "tokens_generated": tokens,
            "cloud_saved": True,
            "model_size_gb": config.size_gb,
            "command": " ".join(shlex.quote(c) for c in cmd),
        }

    def route_only(self, prompt: str, mode: str = None) -> dict:
        """
        Classify and select a model WITHOUT running it.
        Useful for previewing which model would be selected.
        """
        config, result, tier_used = self.select_model(prompt, mode)
        mode_used = mode or self.mode

        return {
            "model": config.display,
            "model_key": config.model_key,
            "category": result["category"],
            "category_desc": result["description"],
            "confidence": result["confidence"],
            "matched_keywords": result["matched_keywords"][:5],
            "mode": tier_used,
            "thinking": config.thinking,
            "quality": config.quality,
            "expected_speed": config.speed,
            "size_gb": config.size_gb,
            "gguf_path": config.gguf_path,
            "cloud_saved": True,
            "would_run": config.full_path,
        }

    @staticmethod
    def _clean_output(raw: str) -> str:
        """Strip llama.cpp banner, build info, and preamble from output."""
        lines = raw.split("\n")
        # Find where the actual response starts (after the prompt echo)
        output_start = 0
        for i, line in enumerate(lines):
            # llama-cli prints the prompt prefixed with > 
            if line.startswith("> "):
                output_start = i + 1
                break
            # Also skip system / build info lines
            stripped = line.strip()
            if stripped.startswith(("build:", "system_info:", "main:",
                                    "llama_model_loader:", "print_info:",
                                    "llm_load_", "llama_new_",
                                    "serving", " warmed up", "sampling")):
                continue

        result = "\n".join(lines[output_start:]).strip()

        # Remove trailing stats / metadata
        result = re.sub(r"\[ Prompt:.*?\].*?$", "", result, flags=re.DOTALL)
        result = re.sub(r"\nExiting\.\.\..*$", "", result)
        result = re.sub(r"\nllama_perf_.*$", "", result, flags=re.DOTALL)

        # Remove spinner characters from loading
        result = re.sub(r"[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]", "", result)

        # Clean up excessive blank lines
        result = re.sub(r"\n{4,}", "\n\n\n", result)

        return result.strip()


# ── CLI interface ────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Local LLM Transmission — route prompts to the best local model"
    )
    parser.add_argument("prompt", nargs="?", help="The prompt to process")
    parser.add_argument("-m", "--mode", choices=["quality", "fast", "auto", "mtp"],
                        default="quality", help="Routing mode (default: quality). "
                        "mtp = Maximum Throughput Priority (best QS = quality×speed/10)")
    parser.add_argument("--route-only", action="store_true",
                        help="Show which model would be selected without running it")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Timeout in seconds (default: 300)")
    parser.add_argument("--stdin", action="store_true",
                        help="Read prompt from stdin")
    args = parser.parse_args()

    # Get prompt
    if args.stdin:
        prompt = sys.stdin.read().strip()
    elif args.prompt:
        prompt = args.prompt
    else:
        parser.error("Provide a prompt or use --stdin")

    router = LocalLLMRouter(mode=args.mode)

    if args.route_only:
        result = router.route_only(prompt)
        print(f"\n{'='*60}")
        print(f"📋 Category:  {result['category']} — {result['category_desc']}")
        print(f"🎯 Model:     {result['model']}")
        print(f"   Quality:   {result['quality']}/10")
        print(f"   Speed:     {result['expected_speed']} tok/s (expected)")
        print(f"   Size:      {result['size_gb']} GB")
        print(f"   Thinking:  {result['thinking']}")
        print(f"   Confidence: {result['confidence']}")
        print(f"   Keywords:  {result['matched_keywords']}")
        print(f"   Mode:      {result['mode']}")
        print(f"   Path:      {result['would_run']}")
        print(f"{'='*60}")
        print(f"☁️  Cloud tokens saved: {'YES' if result['cloud_saved'] else 'NO'}")
        return

    result = router.run(prompt, timeout=args.timeout)

    if "error" in result:
        print(f"❌ Error: {result['error']}")
        print(f"   Model: {result['model']}")
        return

    print(f"\n{'='*60}")
    print(f"📋 Category:  {result['category']} — {result.get('category_desc','')}")
    print(f"🎯 Model:     {result['model']} (Q={result['quality']}/10)")
    print(f"⏱️  Time:      {result['wall_time_s']}s | {result['actual_tps']} tok/s")
    print(f"🧠 Thinking:  {result['thinking']}")
    print(f"{'='*60}\n")
    print(result["output"])
    print(f"\n{'='*60}")
    if result["cloud_saved"]:
        print("Cloud tokens saved: YES")
    else:
        print("Cloud tokens saved: NO")
    print(f"   Mode: {result['mode']} | {result['tokens_generated']} tokens generated")


if __name__ == "__main__":
    import sys
    main()