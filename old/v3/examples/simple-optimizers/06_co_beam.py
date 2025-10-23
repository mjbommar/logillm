"""
Beam Co-Optimizer quickstart: run a small beam across examples → instructions → hyperparams.

Run: uv run python examples/simple-optimizers/06_co_beam.py
Requires: one of GEMINI_API_KEY/GOOGLE_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY in .env
"""

import asyncio
import json
import os
import re

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.core.prompts.common import classification_json_instructions
from logillm.optimizers import CoOptimizer, CoOptimizeConfig, Objective
from logillm.providers.credentials import load_dotenv_if_missing
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


def choose_provider():
    gk = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gk:
        return ProviderFactory.create_google(api_key=gk, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash"))
    ok = os.getenv("OPENAI_API_KEY")
    if ok:
        return ProviderFactory.create_openai(api_key=ok, model=os.getenv("LOGILLM_OPENAI_MODEL", "gpt-4o-mini"))
    ak = os.getenv("ANTHROPIC_API_KEY")
    if ak:
        return ProviderFactory.create_anthropic(api_key=ak, model=os.getenv("LOGILLM_ANTHROPIC_MODEL", "claude-3-haiku"))
    raise RuntimeError("No provider API key found. Configure your .env.")


async def main() -> None:
    load_dotenv_if_missing()
    provider = choose_provider()
    categories = ["billing", "technical", "account", "general"]
    instr = classification_json_instructions(categories)

    # Small labeled dataset + a pool we can select demos from
    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
        {"text": "Forgot my password.", "category": "account"},
        {"text": "Do you have a phone number?", "category": "general"},
    ]
    pool = [
        {"text": "Refund not processed yet", "category": "billing", "score": 0.9},
        {"text": "Error when uploading file", "category": "technical", "score": 0.8},
        {"text": "Can't login to my account", "category": "account", "score": 0.7},
        {"text": "What's your phone number?", "category": "general", "score": 0.6},
    ]

    cfg = CoOptimizeConfig(
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy"),
        use_examples=True,
        use_instructions=True,
        use_hyperparams=True,
        use_adapter=False,
        use_model=False,
        beam_size=2,
        per_candidate_expansions=2,
        jsonl_path="logs/optim.jsonl",
    )

    # Live event tailer to print JSONL optimization events as they happen
    async def tail_events(path: str, stop: asyncio.Event) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a+", encoding="utf-8") as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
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
                elif et == "trial_evaluation_result":
                    card = data.get("trial_card") or {}
                    metrics = card.get("metrics") or {}
                    acc = metrics.get("accuracy")
                    usage = card.get("usage") or {}
                    cost = usage.get("total_cost")
                    params = card.get("generation_params") or {}
                    notes = card.get("notes") or ""
                    m = re.search(r"(\d+).*demonstration", notes)
                    demos = int(m.group(1)) if m else None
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
                elif et == "trial_evaluation_progress":
                    if data.get("beam_top_k"):
                        tops = data.get("beam_top_k")
                        print(f"[{tag}] round beam topK: " + ", ".join(f"{t.get('score'):.3f}" for t in tops if isinstance(t.get('score'), (int,float)))), flush=True)
                elif et == "optimization_run_end":
                    print(f"[{tag}] run end", flush=True)

    stop = asyncio.Event()
    tail_task = asyncio.create_task(tail_events("logs/optim.jsonl", stop))

    co = CoOptimizer(provider, SupportTicketClassification, cfg)
    res = await co.optimize(dataset=dataset, train_pool=pool, instructions=instr, categories=categories)

    stop.set()
    try:
        await asyncio.wait_for(tail_task, timeout=1.0)
    except asyncio.TimeoutError:
        tail_task.cancel()

    print("Beam Co-Optimization Result")
    print("Scores:", {k: round(v, 4) for k, v in res.get("scores", {}).items()})
    print("Best instructions:\n", res.get("instructions"))
    print("Best params:", res.get("generation_params"))
    print("Demos:", len(res.get("examples", [])))


if __name__ == "__main__":
    asyncio.run(main())
