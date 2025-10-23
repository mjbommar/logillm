"""
Realistic Beam Co-Optimizer: harder dataset, weak baseline prompt, measurable improvements.

Goal:
- Start from an underspecified instruction so baseline accuracy is mediocre.
- Use beam co-optimization (Examples → Instructions → Hyperparams) to improve.

Run: uv run python examples/simple-optimizers/07_co_beam_realistic.py
Requires: GEMINI_API_KEY or GOOGLE_API_KEY (or OPENAI/ANTHROPIC keys with minor edits below)
"""

import asyncio
import json
import os
import re
import time

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers import CoOptimizer, CoOptimizeConfig, Objective
from logillm.optimizers.evaluate import dataset as _eval_mod
from logillm.optimizers.observability import OptimizationJSONLWriter
from logillm.providers.credentials import load_dotenv_if_missing
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


def choose_provider():
    gk = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gk:
        print("Using Google/Gemini provider")
        return ProviderFactory.create_google(api_key=gk, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash"))
    ok = os.getenv("OPENAI_API_KEY")
    if ok:
        print("Using OpenAI provider")
        return ProviderFactory.create_openai(api_key=ok, model=os.getenv("LOGILLM_OPENAI_MODEL", "gpt-4o-mini"))
    ak = os.getenv("ANTHROPIC_API_KEY")
    if ak:
        print("Using Anthropic provider")
        return ProviderFactory.create_anthropic(api_key=ak, model=os.getenv("LOGILLM_ANTHROPIC_MODEL", "claude-3-haiku"))
    raise RuntimeError("No provider API key found. Configure your .env.")


def build_dataset() -> tuple[list[dict], list[dict], list[str]]:
    # Five categories with overlapping phrasing to create genuine ambiguity.
    cats = ["billing", "technical", "account", "shipping", "general"]
    dev = [
        {"text": "Charged twice for my order", "category": "billing"},
        {"text": "Payment declined at checkout", "category": "billing"},
        {"text": "Refund still not received", "category": "billing"},
        {"text": "App freezes when uploading photos", "category": "technical"},
        {"text": "Getting error 500 on dashboard", "category": "technical"},
        {"text": "Website is very slow today", "category": "technical"},
        {"text": "Can't log in after password reset", "category": "account"},
        {"text": "Email change didn't work", "category": "account"},
        {"text": "2FA code never arrives", "category": "account"},
        {"text": "Package stuck in transit", "category": "shipping"},
        {"text": "Tracking hasn't updated in days", "category": "shipping"},
        {"text": "Courier says delivered but not here", "category": "shipping"},
        {"text": "Do you ship internationally?", "category": "general"},
        {"text": "Where can I find your pricing?", "category": "general"},
        {"text": "How do I contact support?", "category": "general"},
        # Edge/overlaps
        {"text": "Charged after canceling my account", "category": "billing"},
        {"text": "Password change led to charge on card", "category": "billing"},
    ]
    pool = [
        {"text": "Double charge on statement", "category": "billing", "score": 0.9},
        {"text": "Refund taking too long", "category": "billing", "score": 0.8},
        {"text": "Payment keeps failing", "category": "billing", "score": 0.7},
        {"text": "App crashes during upload", "category": "technical", "score": 0.9},
        {"text": "Seeing 500 error on pages", "category": "technical", "score": 0.8},
        {"text": "Performance degraded this morning", "category": "technical", "score": 0.7},
        {"text": "Can't access my account", "category": "account", "score": 0.9},
        {"text": "Login email not updating", "category": "account", "score": 0.8},
        {"text": "Authenticator app not linking", "category": "account", "score": 0.7},
        {"text": "Package delayed", "category": "shipping", "score": 0.9},
        {"text": "Tracking number invalid", "category": "shipping", "score": 0.8},
        {"text": "Delivery marked but missing", "category": "shipping", "score": 0.7},
        {"text": "Do you have a phone number?", "category": "general", "score": 0.9},
        {"text": "Is there a student discount?", "category": "general", "score": 0.8},
        {"text": "How to reach billing?", "category": "general", "score": 0.7},
    ]
    return dev, pool, cats


async def measure_baseline(provider, dataset: list[dict], weak_instructions: str) -> float:
    writer = OptimizationJSONLWriter("logs/optim.jsonl")
    run_id = f"baseline_{int(time.time()*1000)%1_000_000}"
    score, _ = await _eval_mod.evaluate_dataset(
        writer=writer,
        run_id=run_id,
        trial_id=f"trial_{run_id}",
        provider=provider,
        signature=SupportTicketClassification,
        dataset=dataset,
        adapter_format=AdapterFormat.JSON,
        metric="accuracy",
        instructions=weak_instructions,
        use_cache=True,
    )
    return float(score)


async def main() -> None:
    load_dotenv_if_missing()
    provider = choose_provider()
    dev, pool, categories = build_dataset()

    # Weak baseline prompt: intentionally under-specified so we have room to improve
    weak_instructions = "Classify the ticket into one category."

    # Live event tailer to print JSONL optimization events as they happen
    async def tail_events(path: str, stop: asyncio.Event) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Follow only newly appended events in this session
        with open(path, "a+", encoding="utf-8") as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
        # Reopen for reading to avoid buffering surprises
        with open(path, "r", encoding="utf-8") as f:
            f.seek(pos)
            while not stop.is_set():
                line = f.readline()
                if not line:
                    await asyncio.sleep(0.25)
                    continue
                try:
                    evt = json.loads(line)
                except Exception:
                    continue
                et = evt.get("event_type")
                data = evt.get("data", {}) or {}
                run_id = evt.get("run_id") or ""
                trial_id = evt.get("trial_id") or ""

                def tag_from_run(rid: str) -> str:
                    if not isinstance(rid, str):
                        return "OPTIM"
                    if rid.startswith("run_co_"):
                        return "CO"
                    if rid.startswith("run_examples_"):
                        return "EXAMPLES"
                    if rid.startswith("run_grid_") or rid.startswith("run_lhs_") or rid.startswith("run_bayes_"):
                        return "HPARAMS"
                    return "INSTRUCT" if rid.startswith("run_") else "OPTIM"

                tag = tag_from_run(run_id)

                if et == "optimization_run_start":
                    obj = data.get("objective")
                    print(f"[{tag}] run start (objective={obj})", flush=True)
                elif et == "stage_start":
                    print(f"[{tag}] stage start: {data.get('stage_type')} → {data.get('component_id')}", flush=True)
                elif et == "trial_start":
                    proposed_by = data.get("proposed_by")
                    changes = data.get("changes") or []
                    kinds = list({c.get("type") for c in changes if isinstance(c, dict) and c.get("type")})
                    if proposed_by:
                        print(f"[{tag}] trial start {trial_id} proposed_by={proposed_by}", flush=True)
                    elif kinds:
                        print(f"[{tag}] trial start {trial_id} changes={kinds}", flush=True)
                    else:
                        print(f"[{tag}] trial start {trial_id}", flush=True)
                elif et == "trial_mutations_applied":
                    # Print masked instruction diffs succinctly
                    ch = (data.get("changes") or [])
                    for c in ch:
                        if c.get("type") == "prompt_instructions":
                            ctx = c.get("context") or {}
                            diff = ctx.get("diff") or "(diff masked)"
                            # Show only first few lines of the masked diff
                            diff_lines = str(diff).splitlines()[:8]
                            print("[INSTRUCT] instructions mutated (masked diff):", flush=True)
                            for dl in diff_lines:
                                print("  " + dl, flush=True)
                elif et == "trial_evaluation_result":
                    card = data.get("trial_card") or {}
                    metrics = card.get("metrics") or {}
                    acc = metrics.get("accuracy")
                    usage = card.get("usage") or {}
                    cost = usage.get("total_cost")
                    params = card.get("generation_params") or {}
                    notes = card.get("notes") or ""
                    # Extract demos count if present in notes
                    demos = None
                    m = re.search(r"(\d+).*demonstration", notes)
                    if m:
                        demos = int(m.group(1))
                    extras = []
                    if isinstance(demos, int):
                        extras.append(f"demos={demos}")
                    if "temperature" in params:
                        extras.append(f"temp={params.get('temperature')}")
                    if "top_p" in params:
                        extras.append(f"top_p={params.get('top_p')}")
                    if "max_tokens" in params:
                        extras.append(f"max_tokens={params.get('max_tokens')}")
                    extra_str = ("; ".join(extras)) if extras else ""
                    acc_str = f"acc={acc:.4f}" if isinstance(acc, (int, float)) else "acc=?"
                    cost_str = f"cost=${cost:.4f}" if isinstance(cost, (int, float)) else "cost=?"
                    if extra_str:
                        print(f"[{tag}] trial result {trial_id} {acc_str} {cost_str} ({extra_str})", flush=True)
                    else:
                        print(f"[{tag}] trial result {trial_id} {acc_str} {cost_str}", flush=True)
                elif et == "stage_end":
                    print(f"[{tag}] stage end: {data.get('stage_type')}", flush=True)
                elif et == "optimization_run_end":
                    best = data.get("best") or {}
                    best_score = best.get("score") or data.get("best_score")
                    imp = data.get("improvement_vs_baseline")
                    if best_score is not None:
                        if imp is not None:
                            print(f"[{tag}] run end best_score={best_score:.4f} (+{imp:.4f})", flush=True)
                        else:
                            try:
                                print(f"[{tag}] run end best_score={float(best_score):.4f}", flush=True)
                            except Exception:
                                print(f"[{tag}] run end", flush=True)

    stop = asyncio.Event()
    tail_task = asyncio.create_task(tail_events("logs/optim.jsonl", stop))

    print("Provider:", getattr(getattr(provider, "provider_type", None), "value", "?"), getattr(provider, "model", "?"))
    print("Dataset:", len(dev), "dev", "/", len(pool), "pool")
    print("Baseline: evaluating weak instructions…", flush=True)
    base = await measure_baseline(provider, dev, weak_instructions)
    print("Baseline accuracy:", round(base, 4))

    cfg = CoOptimizeConfig(
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy"),
        use_examples=True,
        use_instructions=True,
        use_hyperparams=True,
        use_adapter=False,
        use_model=False,
        beam_size=3,
        per_candidate_expansions=3,
        jsonl_path="logs/optim.jsonl",
    )
    co = CoOptimizer(provider, SupportTicketClassification, cfg)
    print(f"Beam: size={cfg.beam_size}, expansions={cfg.per_candidate_expansions}")
    print("Starting beam co-optimization (examples → instructions → hparams)…", flush=True)
    res = await co.optimize(dataset=dev, train_pool=pool, instructions=weak_instructions, categories=categories)

    # Stop the live tailer and give it a moment to flush
    stop.set()
    try:
        await asyncio.wait_for(tail_task, timeout=1.0)
    except asyncio.TimeoutError:
        tail_task.cancel()

    print("\nRealistic Beam Co-Optimization Result")
    print("Baseline accuracy:", round(base, 4))
    step_scores = {k: round(v, 4) for k, v in res.get("scores", {}).items()}
    print("Step scores:", step_scores)
    best_params = res.get("generation_params") or {}
    print("Best params:", {k: best_params.get(k) for k in ("temperature", "top_p", "max_tokens") if k in best_params})
    demos = res.get("examples", []) or []
    print("Demos:", len(demos))
    if demos:
        # Show a quick preview of the first 2 demo inputs
        prev = []
        for ex in demos[:2]:
            txt = ((ex or {}).get("input", {}) or {}).get("text")
            lab = ((ex or {}).get("output", {}) or {}).get("category")
            if isinstance(txt, str) and isinstance(lab, str):
                prev.append(f"- '{txt}' → {lab}")
        if prev:
            print("Demo preview:")
            for ln in prev:
                print(ln)
    best_instr = res.get("instructions") or weak_instructions
    if best_instr != weak_instructions:
        print("\nInstructions updated (diff masked in logs). New text:")
        print(best_instr)
    else:
        print("\nInstructions unchanged.")


if __name__ == "__main__":
    asyncio.run(main())
