"""Runtime steering controller that executes generation with compiled activation interventions.

Concurrency model
-----------------
The loaded model, its hook manager and the active steering vectors are single
shared objects. Two requests interleaving generation on them can swap each
other's plans mid-decode, and the hooks inject whatever vector happens to be
configured at that moment. Every path that touches steering state or the model
therefore runs under one re-entrant lock, and per-request personality overrides
are passed in as an immutable plan that is applied and restored *inside* that
lock rather than written to shared state by the caller.

This is a serialized inference layer (one generation at a time per loaded
model). It deliberately trades throughput for correctness: parallel execution
on shared mutable hooks is not a sound foundation.
"""

import torch
from typing import Dict, List, Optional, Tuple, Iterator
from transformers import TextIteratorStreamer
from threading import Thread, RLock
from app.core.types import (
    CompiledSteeringPlan,
    ModelCalibrationProfile,
    CompatibilityReport
)
from app.steering.hooks import ActivationHookManager
from app.steering.compatibility import CompatibilityValidator
from app.steering.layer_budget import select_injection_layers


class SteeringController:
    def __init__(self, model, tokenizer, hook_manager: ActivationHookManager, model_key: str = ""):
        self.model = model
        self.tokenizer = tokenizer
        self.hook_manager = hook_manager
        self.model_key = model_key or ""
        self.current_plan: Optional[CompiledSteeringPlan] = None
        self.current_mcp: Optional[ModelCalibrationProfile] = None
        self.master_enabled: bool = True
        # Serializes plan application, generation and streaming.
        self._inference_lock = RLock()
        # Compatibility validation hashes the vocabulary and inspects the model,
        # so it is computed once per (mcp, model) pair rather than per request.
        self._compat_cache: Dict[Tuple[str, str], CompatibilityReport] = {}

    def set_master_enabled(self, enabled: bool):
        """Global kill-switch controlling steering intervention."""
        with self._inference_lock:
            self.master_enabled = enabled
            self.hook_manager.set_steering_enabled(enabled)

    # ── Plan application ─────────────────────────────────────────────────────
    def apply_plan(
        self,
        plan: CompiledSteeringPlan,
        mcp: ModelCalibrationProfile,
        model_key: Optional[str] = None,
    ):
        """Apply a compiled plan as the standing (system) configuration."""
        with self._inference_lock:
            if model_key:
                self.model_key = model_key
            self._apply_plan_locked(plan, mcp)

    def _compatibility(self, mcp: ModelCalibrationProfile) -> CompatibilityReport:
        key = (mcp.mcp_id, self.model_key)
        report = self._compat_cache.get(key)
        if report is None:
            report = CompatibilityValidator.validate(
                mcp, self.model, self.hook_manager, self.model_key, self.tokenizer
            )
            self._compat_cache[key] = report
        return report

    @staticmethod
    def _add_warnings(plan: CompiledSteeringPlan, messages: List[str]):
        for msg in messages:
            if msg not in plan.compatibility_warnings:
                plan.compatibility_warnings.append(msg)

    def _apply_plan_locked(self, plan: CompiledSteeringPlan, mcp: ModelCalibrationProfile):
        """Prepare hook manager with compiled layer weights and steering vectors."""
        self.current_plan = plan
        self.current_mcp = mcp

        if not plan.enabled or not self.master_enabled:
            self.hook_manager.set_steering_enabled(False)
            return

        # ── Robust Calibration Compatibility Validation (Blueprint Section 13) ──
        compat_report = self._compatibility(mcp)
        if not compat_report.is_compatible:
            self._add_warnings(plan, compat_report.violations)
            self.hook_manager.set_steering_enabled(False)
            print(f"[SteeringController] ERROR: REJECTED MCP '{mcp.mcp_id}' due to compatibility violations: {compat_report.violations}", flush=True)
            return

        if compat_report.warnings:
            self._add_warnings(plan, compat_report.warnings)

        # Use orthogonalized vectors if compiler produced them
        ortho_vecs = getattr(plan, "_orthogonalized_vecs", None) or \
                     plan.__dict__.get("_orthogonalized_vecs", None)

        combined_vectors: Dict[int, torch.Tensor] = {}
        multipliers: Dict[int, float] = {}
        applied_scales: Dict[int, float] = {}

        for layer_idx_raw, trait_alphas in plan.resolved_layer_weights.items():
            layer_idx = int(layer_idx_raw)
            composite_vec = None
            total_weight = 0.0

            for trait_id, alpha in trait_alphas.items():
                # Prefer orthogonalized vector; fall back to raw MCP vector
                raw_vec = None
                if ortho_vecs and trait_id in ortho_vecs:
                    raw_vec = ortho_vecs[trait_id].get(layer_idx)
                if raw_vec is None and trait_id in mcp.vectors:
                    trait_dict = mcp.vectors[trait_id]
                    raw_vec = trait_dict.get(layer_idx) or trait_dict.get(str(layer_idx))

                if raw_vec is not None:
                    vec_tensor = torch.tensor(raw_vec, dtype=self.model.dtype, device=self.model.device)
                    if composite_vec is None:
                        composite_vec = alpha * vec_tensor
                    else:
                        composite_vec = composite_vec + (alpha * vec_tensor)
                    total_weight += abs(alpha)

            if composite_vec is None or total_weight <= 0:
                continue

            # ── Magnitude normalisation ──────────────────────────────────────
            # Unit trait vectors summed across traits grow as sqrt(sum(alpha^2)),
            # so a 3-trait preset injects far harder than a 1-trait preset and
            # over-steers the model. Keep the composite direction but clamp its
            # length to the strongest single trait's alpha.
            #
            # Consequence, recorded in the plan so it is visible rather than
            # implicit: every trait at this layer is scaled by the same factor,
            # so the slider value alone is not the delivered magnitude. The
            # effective per-trait alpha is alpha * scale.
            composite_norm = float(composite_vec.norm().item())
            dominant_alpha = max(abs(a) for a in trait_alphas.values())
            scale = 1.0
            if composite_norm > 1e-8 and dominant_alpha > 0.0 and composite_norm > dominant_alpha:
                scale = dominant_alpha / composite_norm
                composite_vec = composite_vec * scale
            applied_scales[layer_idx] = round(scale, 4)
            combined_vectors[layer_idx] = composite_vec
            multipliers[layer_idx] = 1.0

        if applied_scales and any(abs(s - 1.0) > 1e-4 for s in applied_scales.values()):
            scaled_layers = sorted(l for l, s in applied_scales.items() if abs(s - 1.0) > 1e-4)
            self._add_warnings(plan, [
                f"Composite magnitude clamped on layers {scaled_layers} "
                f"(scale {min(applied_scales.values()):.3f}-{max(applied_scales.values()):.3f}); "
                f"each trait's delivered strength is alpha x scale."
            ])
        plan.__dict__["_applied_scales"] = applied_scales

        # ── Model-size guard (defence in depth) ──────────────────────────────
        # A plan compiled without a layer count still cannot exceed what the
        # loaded model can take: every extra hooked layer costs a Python
        # callback on every forward pass and compounds the injected direction.
        if combined_vectors:
            kept, budget_notes = select_injection_layers(
                sorted(combined_vectors), self.hook_manager.num_layers
            )
            if budget_notes:
                self._add_warnings(plan, budget_notes)
            combined_vectors = {l: combined_vectors[l] for l in kept}
            multipliers = {l: v for l, v in multipliers.items() if l in combined_vectors}

        target_layers = list(combined_vectors.keys())
        if target_layers:
            self.hook_manager.attach_hooks(target_layers)
            self.hook_manager.configure_steering(
                steering_vectors=combined_vectors,
                multipliers=multipliers,
                enabled=True
            )
            warnings = getattr(plan, "compatibility_warnings", [])
            warn_str = f" [WARNING: {len(warnings)} ortho warnings]" if warnings else ""
            print(f"Steering configured on layers {target_layers} with combined vectors.{warn_str}", flush=True)
        else:
            self.hook_manager.set_steering_enabled(False)

    def _restore_locked(
        self,
        previous_plan: Optional[CompiledSteeringPlan],
        previous_mcp: Optional[ModelCalibrationProfile],
    ):
        """Put the standing plan back after a per-request override."""
        if previous_plan is None or previous_mcp is None:
            self.current_plan = previous_plan
            self.current_mcp = previous_mcp
            self.hook_manager.set_steering_enabled(False)
            return
        self._apply_plan_locked(previous_plan, previous_mcp)

    # ── Generation ───────────────────────────────────────────────────────────
    def _resolve_steering(self, steered: bool) -> bool:
        return (
            steered
            and self.master_enabled
            and (self.current_plan is not None and self.current_plan.enabled)
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 40,
        temperature: float = 0.0,
        top_p: float = 0.9,
        steered: bool = True,
        plan: Optional[CompiledSteeringPlan] = None,
    ) -> str:
        """Generate response tokens with optional activation steering.

        `plan` is an immutable per-request override (e.g. trait overrides on an
        API call). It is applied inside the inference lock and the standing plan
        is restored before the lock is released, so a concurrent request can
        never observe this request's personality.
        """
        with self._inference_lock:
            override = plan is not None and steered and self.master_enabled
            previous: Tuple[Optional[CompiledSteeringPlan], Optional[ModelCalibrationProfile]] = (
                self.current_plan, self.current_mcp
            )
            if override:
                if self.current_mcp is None:
                    print("[SteeringController] Per-request plan ignored: no MCP is loaded.", flush=True)
                    override = False
                else:
                    self._apply_plan_locked(plan, self.current_mcp)

            try:
                self.hook_manager.set_steering_enabled(self._resolve_steering(steered))
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
                prompt_len = inputs["input_ids"].shape[1]

                with torch.no_grad():
                    gen_kwargs = {
                        "max_new_tokens": max_new_tokens,
                        "use_cache": True,  # KV cache for 3x-5x faster autoregressive decoding on CPU
                        "pad_token_id": self.tokenizer.eos_token_id or self.tokenizer.pad_token_id
                    }
                    if temperature > 0:
                        gen_kwargs["temperature"] = temperature
                        gen_kwargs["top_p"] = top_p
                        gen_kwargs["do_sample"] = True
                    else:
                        gen_kwargs["do_sample"] = False

                    outputs = self.model.generate(**inputs, **gen_kwargs)

                new_tokens = outputs[0][prompt_len:]
                return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            finally:
                self.hook_manager.set_steering_enabled(self.master_enabled)
                if override:
                    self._restore_locked(*previous)

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.0,
        top_p: float = 0.9,
        steered: bool = True,
        plan: Optional[CompiledSteeringPlan] = None,
    ) -> Iterator[str]:
        """Generate tokens one at a time using TextIteratorStreamer (runs in background thread).

        The inference lock is held for the whole stream, including the final
        join: if the consumer disconnects mid-generation the worker thread is
        still touching the shared model and hooks, and letting another request
        in before it finishes is exactly how steering state gets corrupted.
        """
        self._inference_lock.acquire()
        override = False
        previous: Tuple[Optional[CompiledSteeringPlan], Optional[ModelCalibrationProfile]] = (
            self.current_plan, self.current_mcp
        )
        try:
            if plan is not None and steered and self.master_enabled and self.current_mcp is not None:
                self._apply_plan_locked(plan, self.current_mcp)
                override = True

            self.hook_manager.set_steering_enabled(self._resolve_steering(steered))

            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True
            )

            gen_kwargs = {
                **inputs,
                "streamer": streamer,
                "max_new_tokens": max_new_tokens,
                "use_cache": True,
                "pad_token_id": self.tokenizer.eos_token_id or self.tokenizer.pad_token_id,
            }
            if temperature > 0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                gen_kwargs["do_sample"] = True
            else:
                gen_kwargs["do_sample"] = False

            def _run():
                try:
                    with torch.no_grad():
                        self.model.generate(**gen_kwargs)
                finally:
                    streamer.end()

            thread = Thread(target=_run, daemon=True)
            thread.start()

            try:
                # Yield tokens as they arrive from the streamer
                for token_text in streamer:
                    yield token_text
            finally:
                thread.join()
        finally:
            self.hook_manager.set_steering_enabled(self.master_enabled)
            if override:
                self._restore_locked(*previous)
            self._inference_lock.release()
