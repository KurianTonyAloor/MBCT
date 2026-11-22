"""Personality Compiler: maps Universal Behaviour Profile (UBP) to MCP layer injection weights.

Phase 4 addition: cosine-similarity check + vector orthogonalization.

Orthogonalization is a full modified Gram-Schmidt sweep over the accumulated
basis at each layer, not a pairwise pass against the previously visited trait.
With three or more traits, pairwise projection leaves the third trait correlated
with the *first* one after only its component along the second has been removed,
so the compiled plan would still inject a shared direction.
"""

import uuid
import math
from typing import Dict, List, Optional
from app.core.types import (
    UniversalBehaviourProfile,
    ModelCalibrationProfile,
    CompiledSteeringPlan
)
from app.steering.layer_budget import select_injection_layers


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: List[float]) -> float:
    return math.sqrt(_dot(v, v))


def _cosine(a: List[float], b: List[float]) -> float:
    na, nb = _norm(a), _norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return _dot(a, b) / (na * nb)


def _gram_schmidt_project_out(vec: List[float], basis: List[float]) -> List[float]:
    """Remove the component of `vec` along `basis` (one Gram-Schmidt step)."""
    nb = _norm(basis)
    if nb < 1e-9:
        return vec
    proj_coeff = _dot(vec, basis) / (nb * nb)
    return [v - proj_coeff * b for v, b in zip(vec, basis)]


def _orthogonalize_against_basis(
    vec: List[float],
    basis: List[List[float]],
) -> List[float]:
    """Complete modified Gram-Schmidt against every vector already in `basis`.

    Modified Gram-Schmidt re-projects the *residual* at each step (rather than
    the original vector), which is what keeps the result orthogonal to the whole
    accumulated basis instead of only to the last basis vector.
    """
    residual = list(vec)
    for basis_vec in basis:
        residual = _gram_schmidt_project_out(residual, basis_vec)
        if _norm(residual) < 1e-9:
            break
    return residual


class PersonalityCompiler:
    # Cosine-similarity threshold above which a warning (or orthogonalization) triggers
    SIMILARITY_WARN_THRESHOLD = 0.60
    SIMILARITY_ORTHO_THRESHOLD = 0.75  # High-overlap cutoff used in warning text

    @staticmethod
    def compile(
        ubp: UniversalBehaviourProfile,
        mcp: ModelCalibrationProfile,
        active_trait_toggles: Optional[Dict[str, bool]] = None,
        orthogonalize: bool = True,
        num_layers: int = 0
    ) -> CompiledSteeringPlan:
        """Compile model-independent slider values into model-specific layer injection weights.

        Steps:
          1. Map each UBP slider → alpha per layer (centered at 0.5 neutral).
          2. At each layer, run modified Gram-Schmidt over the active trait
             vectors so every trait direction is orthogonal to the ones before it.
          3. Warn for traits whose raw vectors overlapped a trait already anchored.
        """
        active_toggles = active_trait_toggles or {}
        # num_layers lets the plan respect the target model's depth: the MCP's
        # layer list is only a candidate set, not a promise that every one of
        # those layers should be perturbed on a smaller model.
        resolved_weights: Dict[int, Dict[str, float]] = {}
        warnings: List[str] = []

        # Default scale for unit steering vectors
        DEFAULT_BASE_SCALE = 2.5

        # ── Step 1: Compute alphas ───────────────────────────────────────────
        trait_alphas: Dict[str, float] = {}
        for trait_id, slider_val in ubp.traits.items():
            if active_toggles.get(trait_id, True) is False:
                continue
            if trait_id not in mcp.vectors:
                warnings.append(f"Trait '{trait_id}' has no calibrated vectors in MCP '{mcp.mcp_id}'.")
                continue

            centered = (slider_val - 0.5) * 2.0  # −1 to +1
            trait_curve = mcp.strength_curves.get(trait_id, {})
            max_alpha = trait_curve.get("max_alpha", DEFAULT_BASE_SCALE)
            alpha = centered * max_alpha

            if abs(alpha) < 1e-4:
                continue  # Neutral slider → no injection
            trait_alphas[trait_id] = alpha

        active_traits = list(trait_alphas.keys())

        # ── Step 2: Per-layer Gram-Schmidt sweep ─────────────────────────────
        all_layers: set = set()
        for trait_id in active_traits:
            layers = mcp.chosen_layers.get(trait_id, list(mcp.vectors[trait_id].keys()))
            all_layers.update(int(l) for l in layers)

        # ── Model-size guard: how many layers can this model actually take? ──
        kept_layers, budget_notes = select_injection_layers(sorted(all_layers), num_layers)
        all_layers = set(kept_layers)
        warnings.extend(budget_notes)

        orthogonalized_vecs: Dict[str, Dict[int, List[float]]] = {
            t: {} for t in active_traits
        }
        for trait_id in active_traits:
            for layer_raw, vec in mcp.vectors[trait_id].items():
                orthogonalized_vecs[trait_id][int(layer_raw)] = list(vec)

        # Trait order is the UBP's declaration order, so a compiled plan is
        # deterministic and the first trait (the anchor) keeps its raw direction.
        for layer_idx in sorted(all_layers):
            basis: List[List[float]] = []
            seen: List[str] = []
            for trait_id in active_traits:
                raw = orthogonalized_vecs[trait_id].get(layer_idx)
                if raw is None:
                    continue

                # Report overlap with every trait already anchored at this layer.
                worst_sim, worst_trait = 0.0, None
                for other_id in seen:
                    other = orthogonalized_vecs[other_id].get(layer_idx)
                    if other is None:
                        continue
                    sim = _cosine(raw, other)
                    if abs(sim) > abs(worst_sim):
                        worst_sim, worst_trait = sim, other_id
                if worst_trait and abs(worst_sim) >= PersonalityCompiler.SIMILARITY_WARN_THRESHOLD:
                    msg = (
                        f"Layer {layer_idx}: traits '{trait_id}' and '{worst_trait}' have "
                        f"cosine similarity {worst_sim:.3f}"
                    )
                    if orthogonalize:
                        warnings.append(msg + f" → orthogonalized '{trait_id}' at layer {layer_idx}.")
                    else:
                        warnings.append(msg + " (above similarity threshold — orthogonalization disabled).")

                if orthogonalize and basis:
                    original_norm = _norm(raw)
                    residual = _orthogonalize_against_basis(raw, basis)
                    residual_norm = _norm(residual)
                    if residual_norm > 1e-6 and original_norm > 1e-12:
                        # Restore the original magnitude so orthogonalization
                        # changes direction only, not intervention strength.
                        scale = original_norm / residual_norm
                        raw = [x * scale for x in residual]
                        orthogonalized_vecs[trait_id][layer_idx] = raw
                    elif residual_norm <= 1e-6:
                        warnings.append(
                            f"Layer {layer_idx}: trait '{trait_id}' lies (almost) entirely in the "
                            f"span of earlier traits; its direction cannot be separated and was left unchanged."
                        )

                basis.append(list(raw))
                seen.append(trait_id)

        # ── Step 3: Build resolved_layer_weights ─────────────────────────────
        # The dict stores ALPHAS per trait; the (possibly orthogonalized) vectors
        # travel alongside as plan metadata and are what the controller injects.
        for trait_id in active_traits:
            alpha = trait_alphas[trait_id]
            layers = mcp.chosen_layers.get(trait_id, list(mcp.vectors[trait_id].keys()))
            for layer_raw in layers:
                layer_idx = int(layer_raw)
                if layer_idx not in all_layers:
                    continue
                if layer_idx not in resolved_weights:
                    resolved_weights[layer_idx] = {}
                resolved_weights[layer_idx][trait_id] = round(alpha, 4)

        plan = CompiledSteeringPlan(
            plan_id=f"plan-{uuid.uuid4().hex[:8]}",
            ubp_id=ubp.profile_id,
            mcp_id=mcp.mcp_id,
            enabled=True,
            active_traits={t: True for t in active_traits},
            resolved_layer_weights=resolved_weights,
            compatibility_warnings=warnings
        )
        # Attach orthogonalized vectors as runtime metadata (used by controller)
        plan.__dict__["_orthogonalized_vecs"] = orthogonalized_vecs
        return plan
