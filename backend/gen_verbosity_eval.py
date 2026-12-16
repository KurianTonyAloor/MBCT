"""Generate outputs for the verbosity pairs under each profile.

Output: CSV with one row per pair: example_id, user_prompt, positive_response,
baseline (unsteered), and one column per evaluated profile.

By default generation has no token cap: it runs until EOS, limited only by the
model context window. Pass --max-new-tokens N to cap it.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pairs", default="artifacts/datasets/eval_pairs_300.json")
    ap.add_argument("--out", default="artifacts/datasets/verbosity_gen_300.csv")
    ap.add_argument("--max-new-tokens", type=int, default=0,
                    help="0 = no token cap (generate until EOS, up to the model context window)")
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
    max_pos = int(getattr(model.config, "max_position_embeddings", 4096) or 4096)
    budgets = []
    for prompt_str in prompts:
        if a.max_new_tokens > 0:
            budgets.append(a.max_new_tokens)
        else:
            prompt_len = int(tok(prompt_str, return_tensors="pt")["input_ids"].shape[1])
            budgets.append(max(1, max_pos - prompt_len))
    print(f"[gen] token budget per prompt: min={min(budgets)} max={max(budgets)}"
          + (f" (capped at {a.max_new_tokens})" if a.max_new_tokens > 0 else " (no cap, context window)"), flush=True)

    # rows: list of dicts
    rows = [{"example_id": p["example_id"], "user_prompt": p["user_prompt"],
             "positive_response": p["positive_response"], "baseline": None} for p in pairs]
    for name in EVALUATED:
        for r in rows:
            r[name] = None

    out_path = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fieldnames = ["example_id", "user_prompt", "positive_response", "baseline"] + EVALUATED

    # Resume: keep answers already written to the output CSV.
    if os.path.exists(out_path):
        with open(out_path, newline="", encoding="utf-8") as f:
            old = {r["example_id"]: r for r in csv.DictReader(f)}
        kept = 0
        for r in rows:
            prev = old.get(r["example_id"])
            if not prev:
                continue
            for col in ["baseline"] + EVALUATED:
                if prev.get(col):
                    r[col] = prev[col]
                    kept += 1
        print(f"[gen] resume: kept {kept} existing answers", flush=True)

    def flush_csv():
        # OneDrive can lock the target path briefly; write a temp file and
        # replace it, retrying on PermissionError.
        tmp_path = out_path + ".tmp"
        for attempt in range(30):
            try:
                with open(tmp_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(rows)
                os.replace(tmp_path, out_path)
                return
            except PermissionError:
                time.sleep(2)
        raise PermissionError(f"could not write {out_path} after retries")

    # Baseline pass
    controller.apply_plan(plans[EVALUATED[0]], mcp)
    controller.master_enabled = False
    t0 = time.time()
    for i, (prompt_str, ntok) in enumerate(zip(prompts, budgets), 1):
        if rows[i - 1]["baseline"]:
            continue
        rows[i - 1]["baseline"] = controller.generate(prompt_str, max_new_tokens=ntok, temperature=0.0, steered=False)
        print(f"[gen] baseline {i}/{len(prompts)}  {time.time()-t0:.0f}s  chars={len(rows[i - 1]['baseline'])}", flush=True)
        flush_csv()
    controller.master_enabled = True

    # Profile passes
    for name in EVALUATED:
        controller.apply_plan(plans[name], mcp)
        t0 = time.time()
        for i, (prompt_str, ntok) in enumerate(zip(prompts, budgets), 1):
            if rows[i - 1][name]:
                continue
            rows[i - 1][name] = controller.generate(prompt_str, max_new_tokens=ntok, temperature=0.0, steered=True)
            print(f"[gen] {name} {i}/{len(prompts)}  {time.time()-t0:.0f}s  chars={len(rows[i - 1][name])}", flush=True)
            flush_csv()

    flush_csv()
    print(f"[gen] wrote {out_path} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
