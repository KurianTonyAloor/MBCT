"""Calibration compatibility and fingerprint validation across model revisions and runtimes.

An MCP is only reusable if it was calibrated at the same activation extraction
point of the same model. Hidden-dimension equality is a crash guard, not a
compatibility proof: two 3072-wide models can carry completely different
activation statistics, and the same weights behind a different tokenizer split
tokens differently, which shifts every pooled response window.

The fingerprint therefore binds the parts that can silently invalidate a vector:
architecture class, hidden size, layer count, vocabulary identity, the resolved
layer module path and the extraction point.
"""

import hashlib
import re
import torch
from typing import Dict, Any, List, Optional
from app.core.types import (
    ModelCalibrationProfile,
    ModelFingerprint,
    CompatibilityReport
)
from app.steering.hooks import ActivationHookManager


EXTRACTION_POINT = "decoder_layer_output_residual_stream"

ARCH_FAMILIES = (
    "phi", "llama", "qwen", "gpt2", "gemma", "mistral", "falcon", "opt", "bloom", "neox",
)


def _hidden_size(config: Any) -> int:
    return int(getattr(
        config, "hidden_size",
        getattr(config, "n_embd", getattr(config, "d_model", 0))
    ) or 0)


def _layer_count(config: Any) -> int:
    return int(getattr(
        config, "num_hidden_layers",
        getattr(config, "n_layer", getattr(config, "num_layers", 0))
    ) or 0)


def _clean_model_key(model_key: str) -> str:
    """Mirror CalibrationService.clean_model_key without importing it (cycle)."""
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", model_key or "")
    if len(clean) > 50:
        clean = clean[-50:]
    return clean.strip("_").lower()


def _vocab_hash(tokenizer: Any) -> str:
    """Stable hash of the tokenizer's vocabulary: a different split is a different model."""
    if tokenizer is None:
        return ""
    cached = getattr(tokenizer, "_mbct_vocab_hash", None)
    if cached:
        return cached
    try:
        vocab = tokenizer.get_vocab()
        keys = sorted(str(k) for k in vocab.keys())
        digest = hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()[:16]
    except Exception:
        return ""
    try:
        tokenizer._mbct_vocab_hash = digest
    except Exception:
        pass
    return digest


class CompatibilityValidator:
    """Validates whether a Model Calibration Profile (MCP) is compatible with a target runtime model."""

    @classmethod
    def compute_fingerprint(
        cls,
        model: Any,
        tokenizer: Any = None,
        model_key: str = "",
        hook_manager: Optional[ActivationHookManager] = None,
    ) -> ModelFingerprint:
        """Generate a deterministic fingerprint from a loaded model and tokenizer."""
        config = getattr(model, "config", None)
        arch = model.__class__.__name__
        hidden_size = _hidden_size(config)
        layer_count = _layer_count(config)
        # getattr's default is evaluated eagerly, which used to crash on any
        # tokenizer that lacks __len__ (as some wrappers do). Resolve defensively.
        vocab_size = getattr(tokenizer, "vocab_size", None) if tokenizer is not None else None
        if not vocab_size:
            try:
                vocab_size = len(tokenizer)
            except TypeError:
                vocab_size = 32000
        precision = str(getattr(model, "dtype", "unknown"))
        device = str(getattr(model, "device", "cpu"))
        vocab_hash = _vocab_hash(tokenizer)
        layer_path = getattr(hook_manager, "layer_module_path", "") or ""
        tokenizer_id = (
            getattr(tokenizer, "name_or_path", "") or getattr(tokenizer, "name", "") or ""
        )

        hash_seed = (
            f"{_clean_model_key(model_key)}:{arch}:{hidden_size}:{layer_count}:"
            f"{vocab_size}:{vocab_hash}:{precision}:{layer_path}:{EXTRACTION_POINT}"
        )
        revision_hash = hashlib.sha256(hash_seed.encode("utf-8")).hexdigest()[:16]

        return ModelFingerprint(
            model_id=model_key or getattr(config, "_name_or_path", "unknown"),
            architecture=arch,
            hidden_size=hidden_size,
            layer_count=layer_count,
            vocab_size=int(vocab_size or 0),
            precision=precision,
            device=device,
            revision_hash=revision_hash,
            tokenizer_id=str(tokenizer_id),
            vocab_hash=vocab_hash,
            layer_module_path=str(layer_path),
            extraction_point=EXTRACTION_POINT,
        )

    @classmethod
    def validate(
        cls,
        mcp: ModelCalibrationProfile,
        model: Any,
        hook_manager: ActivationHookManager,
        model_key: str = "",
        tokenizer: Any = None,
    ) -> CompatibilityReport:
        """
        Validate MCP against live model instance.
        Returns CompatibilityReport with is_compatible bool, violations, and warnings.
        """
        violations: List[str] = []
        warnings: List[str] = []

        live = cls.compute_fingerprint(model, tokenizer, model_key, hook_manager)
        arch = live.architecture
        num_layers = hook_manager.num_layers

        # ── 1. Critical Check: Vector Dimension Match ────────────────────────────
        first_vec_len = None
        for trait_id, layer_dict in mcp.vectors.items():
            for l_key, vec in layer_dict.items():
                if vec and len(vec) > 0:
                    first_vec_len = len(vec)
                    break
            if first_vec_len is not None:
                break

        if first_vec_len is not None and live.hidden_size > 0:
            if first_vec_len != live.hidden_size:
                violations.append(
                    f"FATAL: Vector hidden dimension mismatch. MCP vector dimension is {first_vec_len}, "
                    f"but model '{arch}' hidden_size is {live.hidden_size}. "
                    f"Intervention would crash the residual stream."
                )

        # ── 2. Critical Check: Layer Index Bounds ────────────────────────────────
        all_mcp_layers = set()
        for trait_id, layers in mcp.chosen_layers.items():
            for l in layers:
                all_mcp_layers.add(int(l))

        for l in sorted(all_mcp_layers):
            if l < 0 or l >= num_layers:
                violations.append(
                    f"FATAL: Layer index {l} in MCP exceeds model layer count {num_layers} (valid: 0 to {num_layers - 1})."
                )

        # ── 3. Critical Check: Full Fingerprint Binding ──────────────────────────
        # Compare every component recorded at calibration time. A mismatch means
        # the vectors were derived from activations this model does not produce.
        if mcp.fingerprint is not None:
            fp = mcp.fingerprint

            if fp.layer_count and live.layer_count and fp.layer_count != live.layer_count:
                violations.append(
                    f"FATAL: Layer count mismatch. MCP was calibrated on a {fp.layer_count}-layer "
                    f"model; active model '{arch}' has {live.layer_count} decoder layers."
                )

            if fp.architecture and live.architecture and fp.architecture != live.architecture:
                violations.append(
                    f"FATAL: Architecture mismatch. MCP was calibrated for '{fp.architecture}', "
                    f"active model class is '{live.architecture}'."
                )

            if fp.vocab_hash and live.vocab_hash and fp.vocab_hash != live.vocab_hash:
                violations.append(
                    f"FATAL: Tokenizer identity mismatch (MCP vocab {fp.vocab_hash}, active vocab "
                    f"{live.vocab_hash}). Different tokenization shifts the response token window and "
                    f"invalidates the derived vectors. Recalibrate on this tokenizer."
                )
            elif not fp.vocab_hash:
                warnings.append(
                    "MCP fingerprint carries no tokenizer identity; tokenizer equivalence is unverified."
                )

            if fp.layer_module_path and live.layer_module_path and fp.layer_module_path != live.layer_module_path:
                violations.append(
                    f"FATAL: Layer path mismatch. MCP hooks '{fp.layer_module_path}', active model "
                    f"resolves decoder layers at '{live.layer_module_path}'."
                )
            elif not fp.layer_module_path:
                warnings.append(
                    "MCP fingerprint carries no layer module path; hook placement is unverified."
                )

            if fp.extraction_point != live.extraction_point:
                violations.append(
                    f"FATAL: Activation extraction point mismatch. MCP used '{fp.extraction_point}', "
                    f"runtime uses '{live.extraction_point}'."
                )

            if fp.precision != live.precision:
                warnings.append(
                    f"Precision differs (MCP '{fp.precision}', runtime '{live.precision}'). "
                    f"Steering still applies but magnitudes are not identical."
                )
            if fp.revision_hash and live.revision_hash and fp.revision_hash != live.revision_hash:
                # model_key is part of the hash, so a reload under another
                # identifier is expected to differ; components were compared above.
                warnings.append(
                    f"Fingerprint revision hash differs (MCP '{fp.revision_hash}', runtime "
                    f"'{live.revision_hash}'); the active model was loaded under a different identifier."
                )
        else:
            # Legacy MCP: it only records "<key>-<Arch>", so tokenizer, layer path
            # and extraction point are unverified. Say so instead of implying a
            # full match, and still apply the family check below.
            expected_legacy = f"{_clean_model_key(model_key)}-{arch}".lower()
            mcp_fp_lower = mcp.model_fingerprint.lower()
            if mcp_fp_lower == expected_legacy or arch.lower() in mcp_fp_lower:
                warnings.append(
                    "MCP stores a legacy fingerprint (architecture only). Tokenizer identity, layer "
                    "path and extraction point are unverified; recalibrate to bind them."
                )
            else:
                warnings.append(
                    f"MCP legacy fingerprint '{mcp.model_fingerprint}' does not match runtime "
                    f"'{expected_legacy}'; recalibrate to bind a full fingerprint."
                )

        # ── 4. Architecture Family Check (name heuristic, kept as a backstop) ────
        mcp_fp_text = f"{mcp.model_fingerprint} {mcp.model_id}".lower()
        if mcp.fingerprint is not None and mcp.fingerprint.architecture:
            mcp_fp_text += " " + mcp.fingerprint.architecture.lower()
        active_text = f"{model_key} {arch}".lower()

        mcp_family = next((f for f in ARCH_FAMILIES if f in mcp_fp_text), None)
        active_family = next((f for f in ARCH_FAMILIES if f in active_text), None)

        if mcp_family and active_family and mcp_family != active_family:
            violations.append(
                f"FATAL: Architecture family mismatch. MCP is calibrated for '{mcp_family}', "
                f"but target model is '{active_family}' ({arch}). Steering vectors are non-transferable across different architectures."
            )

        # ── 5. Numerical Vector Sanity Check ─────────────────────────────────────
        has_nans = False
        all_zeros = True
        for trait_id, layer_dict in mcp.vectors.items():
            for l_key, vec in layer_dict.items():
                if vec:
                    for val in vec:
                        if val != 0.0:
                            all_zeros = False
                        if val != val:  # NaN check
                            has_nans = True
                            break

        if has_nans:
            violations.append("FATAL: MCP steering vectors contain NaN values (numerical corruption).")
        if all_zeros and len(mcp.vectors) > 0:
            warnings.append("WARNING: All MCP steering vectors are zero. Steering will have no effect.")

        # Determine overall compatibility
        is_compatible = len(violations) == 0
        if not is_compatible:
            status = "incompatible"
        elif len(warnings) > 0:
            status = "needs_validation"
        else:
            status = "compatible"

        return CompatibilityReport(
            is_compatible=is_compatible,
            status=status,
            target_model=model_key or arch,
            mcp_id=mcp.mcp_id,
            violations=violations,
            warnings=warnings,
            reusable=is_compatible and len(warnings) == 0
        )
