"""Generate ~20-token outputs for the 300 verbosity pairs under each profile.

Output: CSV with one row per pair: example_id, user_prompt, positive_response,
baseline (unsteered), and one column per evaluated profile.
"""
import os
import sys
import json
import csv
import time
import argparse
from typing import Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from app.models.registry import ModelLoader
from app.core.types import ModelCalibrationProfile, UniversalBehaviourProfile
from app.profiles.compiler import PersonalityCompiler
from app.steering.controller import SteeringController

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROFILES: Dict[str, Dict[str, float]] = {
    "Direct Architect": {"directness": 0.95, "formality": 0.80, "verbosity": 0.30},
    "Friendly Mentor": {"directness": 0.30, "formality": 0.20, "verbosity": 0.75, "empathy": 0.90},
    "Brutal Reviewer": {"directness": 1.00, "formality": 0.50, "verbosity": 0.25},
}
EVALUATED = ["Direct Architect", "Friendly Mentor", "Brutal Reviewer"]
MAX_NEW_TOKENS = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pairs", default="artifacts/datasets/eval_pairs_300.json")
    ap.add_argument("--out", default="artifacts/datasets/verbosity_gen_300.csv")
    a = ap.parse_args()

    pairs = json.load(open(os.path.join(ROOT, a.pairs), encoding="utf-8"))
    pairs = [p for p in pairs if p["trait_id"] == "verbosity"]
    if a.limit:
        pairs = pairs[: a.limit]
    print(f"[gen] {len(pairs)} verbosity pairs", flush=True)

    mcp = ModelCalibrationProfile(**json.load(open(os.path.join(ROOT, "artifacts/profiles/mcp_phi-3-mini.json"), encoding="utf-8")))
    model, tok, hm = ModelLoader.load_model("phi-3-mini")
    controller = SteeringController(model, tok, hm)

    plans: Dict[str, any] = {}
    for name in EVALUATED:
        ubp = UniversalBehaviourProfile(profile_id=name.lower().replace(" ", "-"), traits=PROFILES[name])
        plans[name] = PersonalityCompiler.compile(ubp, mcp, num_layers=hm.num_layers)
        print(f"[gen] compiled {name}", flush=True)

    prompts = [ModelLoader.format_prompt([{"role": "user", "content": p["user_prompt"]}], tok, "phi-3-mini") for p in pairs]

    # rows: list of dicts
    rows = [{"example_id": p["example_id"], "user_prompt": p["user_prompt"],
             "positive_response": p["positive_response"], "baseline": None} for p in pairs]
    for name in EVALUATED:
        for r in rows:
            r[name] = None

    # Baseline pass
    controller.apply_plan(plans[EVALUATED[0]], mcp)
    controller.master_enabled = False
    t0 = time.time()
    for i, prompt_str in enumerate(prompts, 1):
        rows[i - 1]["baseline"] = controller.generate(prompt_str, max_new_tokens=MAX_NEW_TOKENS, temperature=0.0, steered=False)
        if i % 10 == 0 or i == len(prompts):
            print(f"[gen] baseline {i}/{len(prompts)}  {time.time()-t0:.0f}s", flush=True)
    controller.master_enabled = True

    # Profile passes
    for name in EVALUATED:
        controller.apply_plan(plans[name], mcp)
        t0 = time.time()
        for i, prompt_str in enumerate(prompts, 1):
            rows[i - 1][name] = controller.generate(prompt_str, max_new_tokens=MAX_NEW_TOKENS, temperature=0.0, steered=True)
            if i % 10 == 0 or i == len(prompts):
                print(f"[gen] {name} {i}/{len(prompts)}  {time.time()-t0:.0f}s", flush=True)

    out_path = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["example_id", "user_prompt", "positive_response", "baseline"] + EVALUATED)
        w.writeheader()
        w.writerows(rows)
    print(f"[gen] wrote {out_path} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
