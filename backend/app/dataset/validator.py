"""Staged validation pipeline for candidate contrastive calibration datasets.

Validation used to be a schema check wearing a scientific name: any record with
two different, non-empty responses was recorded with
``semantic_equivalence="passed"`` and ``factual_consistency="passed"``. That
made a successful JSON parse look like evidence of semantic equivalence and let
factually contradictory pairs into the calibration set, which then contaminates
the derived vectors.

Each stage now returns its own status, the evidence it examined and the
criterion it applied. Stages that need a model we do not have (semantic
equivalence, human review) report ``not_evaluated``/``pending`` instead of
``passed``: an unverified claim is not a pass.

Stages
------
1. schema            -- required fields, types, absurd lengths
2. semantic          -- judge if supplied; fact-token comparison otherwise
3. trait_isolation   -- directional lexical proxy for the requested trait
4. confounds         -- length imbalance, near-duplicate pairs, truncation
5. human_review      -- always pending; sampling is an explicit human step
"""

import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from app.core.types import ValidationResult


PASSED = "passed"
FAILED = "failed"
WARNING = "warning"
NOT_EVALUATED = "not_evaluated"
PENDING = "pending"
DIVERGENT = "divergent"
MATCHED_HEURISTIC = "matched_heuristically"

# Hard bounds. Beyond these a generated pair is almost certainly a runaway
# completion rather than a behavioural contrast.
MIN_FIELD_CHARS = {"user_prompt": 8, "target_response": 3, "contrast_response": 3, "invariant_summary": 10}
MAX_FIELD_CHARS = 6000

# Non-verbosity traits may not differ wildly in length or the vector learns
# length instead of the trait. Outside HARD bounds the pair is rejected.
LENGTH_HARD_RATIO = (0.25, 4.0)
LENGTH_WARN_RATIO = (0.5, 2.0)
NEAR_DUPLICATE_JACCARD = 0.90

HEDGE_TERMS = (
    "might", "may", "maybe", "perhaps", "possibly", "generally", "often", "usually",
    "could", "would", "somewhat", "arguably", "likely", "probably", "i think",
    "in my opinion", "it depends", "tends to", "consider whether", "you might",
)
DIRECTIVE_TERMS = (
    "no.", "no,", "yes.", "must", "requires", "required", "never", "avoid",
    "wrong", "instead", "do not", "don't", "stop", "stay on", "use ", "not.",
)
FORMAL_MARKERS = (
    "regarding", "please be advised", "we appreciate", "kindly", "furthermore",
    "therefore", "however", "approximately", "scheduled", "anticipated", "shall",
    "hereby", "i am writing", "provide an update", "unforeseen",
)
INFORMAL_MARKERS = (
    "hey", "yeah", "okay", "gonna", "wanna", "kinda", "stuff", "cool", "btw",
    "lol", "hang tight", "quick heads up", "mins", "done!", "!", "guys",
)

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_IDENT_RE = re.compile(r"`([^`]+)`")
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}[A-Za-z0-9]*\b")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def _stage(status: str, criterion: str, evidence: Any, note: Optional[str] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"status": status, "criterion": criterion, "evidence": evidence}
    if note:
        out["note"] = note
    return out


def _words(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def _rate(terms: Tuple[str, ...], text: str) -> Tuple[int, float]:
    lowered = text.lower()
    hits = sum(lowered.count(t) for t in terms)
    words = max(len(_words(text)), 1)
    return hits, hits / words


def _fact_tokens(text: str) -> Set[str]:
    """Facts a response asserts: numbers, code identifiers and acronyms."""
    facts: Set[str] = set()
    facts.update(m.group(0).replace(",", "") for m in _NUMBER_RE.finditer(text))
    facts.update(m.group(1).strip().lower() for m in _IDENT_RE.finditer(text))
    for m in _ACRONYM_RE.finditer(text):
        token = m.group(0)
        if len(token) >= 2 and not token[1:].islower():
            facts.add(token.lower())
    return facts


def _content_tokens(text: str) -> Set[str]:
    return {w for w in _words(text) if len(w) > 2}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class DatasetValidator:
    @staticmethod
    def validate_example(
        record: Dict[str, Any],
        trait_id: str,
        judge: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Tuple[bool, ValidationResult]:
        """Validate one contrastive pair. Returns (is_valid, staged result).

        `judge`, when supplied, must return {"equivalent": bool, "reason": str}
        for the pair. Without it, semantic equivalence is *not* claimed.
        """
        stages: Dict[str, Any] = {}
        notes: List[str] = []

        # ── Stage 1: schema ──────────────────────────────────────────────────
        required = ["scenario", "user_prompt", "target_response", "contrast_response", "invariant_summary"]
        missing = [f for f in required if not str(record.get(f, "") or "").strip()]
        if missing:
            stages["schema"] = _stage(
                FAILED,
                "all required fields present and non-empty",
                {"missing": missing},
            )
            return False, ValidationResult(
                schema_valid=False,
                semantic_equivalence=NOT_EVALUATED,
                trait_isolation=FAILED,
                factual_consistency=NOT_EVALUATED,
                notes=[f"Missing or empty required field: '{f}'" for f in missing],
                stages=stages,
            )

        too_short = [
            f for f, minimum in MIN_FIELD_CHARS.items()
            if len(str(record[f]).strip()) < minimum
        ]
        too_long = [f for f in required if len(str(record[f])) > MAX_FIELD_CHARS]
        stages["schema"] = _stage(
            FAILED if (too_short or too_long) else PASSED,
            f"fields >= {MIN_FIELD_CHARS} chars and <= {MAX_FIELD_CHARS} chars",
            {"too_short": too_short, "too_long": too_long},
        )
        if too_short or too_long:
            return False, ValidationResult(
                schema_valid=False,
                semantic_equivalence=NOT_EVALUATED,
                trait_isolation=FAILED,
                factual_consistency=NOT_EVALUATED,
                notes=[f"Field length out of bounds: {too_short or too_long}"],
                stages=stages,
            )

        target = record["target_response"].strip()
        contrast = record["contrast_response"].strip()
        user_prompt = record["user_prompt"].strip()

        # ── Stage 2: semantic equivalence ────────────────────────────────────
        if target.lower() == contrast.lower():
            stages["semantic"] = _stage(
                FAILED, "target and contrast must not be identical", {"identical": True}
            )
            notes.append("Target and contrast responses are identical.")
            semantic_status = FAILED
            factual_status = NOT_EVALUATED
        elif judge is not None:
            try:
                verdict = judge({
                    "user_prompt": user_prompt,
                    "target_response": target,
                    "contrast_response": contrast,
                })
                equivalent = bool(verdict.get("equivalent"))
                semantic_status = PASSED if equivalent else FAILED
                stages["semantic"] = _stage(
                    semantic_status,
                    "external judge confirms both answers assert the same content",
                    {"judge": verdict.get("reason", "")},
                )
                if not equivalent:
                    notes.append(f"Semantic judge rejected pair: {verdict.get('reason', '')}")
            except Exception as exc:  # judge failures must not look like passes
                semantic_status = NOT_EVALUATED
                stages["semantic"] = _stage(
                    NOT_EVALUATED,
                    "external judge confirms both answers assert the same content",
                    {"error": str(exc)},
                    note="Judge raised; equivalence is unverified.",
                )
        else:
            semantic_status = NOT_EVALUATED
            stages["semantic"] = _stage(
                NOT_EVALUATED,
                "external judge confirms both answers assert the same content",
                {"judge_configured": False},
                note="No semantic judge configured; equivalence was not evaluated. "
                     "Schema validity is not evidence of equivalence.",
            )

        # ── Stage 3: factual consistency (fact-token comparison) ─────────────
        if target.lower() != contrast.lower():
            target_facts = _fact_tokens(target)
            contrast_facts = _fact_tokens(contrast)
            if target_facts and contrast_facts:
                only_target = sorted(target_facts - contrast_facts)
                only_contrast = sorted(contrast_facts - target_facts)
                if only_target or only_contrast:
                    factual_status = DIVERGENT
                    stages["factual"] = _stage(
                        DIVERGENT,
                        "no fact asserted by one answer is absent from the other",
                        {"only_in_target": only_target, "only_in_contrast": only_contrast},
                        note="Heuristic comparison of numbers, code identifiers and acronyms.",
                    )
                    notes.append(
                        "Responses assert different facts "
                        f"(only in target: {only_target}; only in contrast: {only_contrast})."
                    )
                else:
                    factual_status = MATCHED_HEURISTIC
                    stages["factual"] = _stage(
                        MATCHED_HEURISTIC,
                        "no fact asserted by one answer is absent from the other",
                        {"facts_compared": len(target_facts)},
                        note="Fact tokens match; broader factual agreement is still unverified.",
                    )
            else:
                factual_status = NOT_EVALUATED
                stages["factual"] = _stage(
                    NOT_EVALUATED,
                    "no fact asserted by one answer is absent from the other",
                    {"target_facts": len(target_facts), "contrast_facts": len(contrast_facts)},
                    note="One or both answers contain no comparable fact tokens.",
                )

        # ── Stage 4: confounds ───────────────────────────────────────────────
        target_words = len(target.split())
        contrast_words = len(contrast.split())
        ratio = target_words / max(contrast_words, 1)
        confound_status = PASSED
        confound_evidence: Dict[str, Any] = {
            "target_words": target_words,
            "contrast_words": contrast_words,
            "length_ratio": round(ratio, 2),
            "trait_expects_length_change": trait_id == "verbosity",
        }

        if trait_id != "verbosity":
            if ratio < LENGTH_HARD_RATIO[0] or ratio > LENGTH_HARD_RATIO[1]:
                confound_status = FAILED
                confound_evidence["length_confound"] = "severe"
            elif ratio < LENGTH_WARN_RATIO[0] or ratio > LENGTH_WARN_RATIO[1]:
                confound_status = WARNING
                confound_evidence["length_confound"] = "moderate"

        overlap = _jaccard(_content_tokens(target), _content_tokens(contrast))
        confound_evidence["token_jaccard"] = round(overlap, 3)
        if overlap >= NEAR_DUPLICATE_JACCARD:
            confound_status = FAILED
            confound_evidence["near_duplicate"] = True
            notes.append("Responses are near-duplicates; there is no behavioural contrast to learn.")

        if contrast.lower().rstrip(".") and target.lower().startswith(contrast.lower().rstrip(".")[:40]):
            confound_status = FAILED
            confound_evidence["truncation"] = True
            notes.append("Contrast response appears to be a truncation of the target.")

        stages["confounds"] = _stage(
            confound_status,
            "length ratio inside 0.25-4.0 (non-verbosity), <90% token overlap, not a truncation",
            confound_evidence,
        )

        # ── Stage 5: trait isolation ─────────────────────────────────────────
        isolation_status, isolation_evidence = DatasetValidator._trait_isolation(
            trait_id, target, contrast
        )
        stages["trait_isolation"] = _stage(
            isolation_status,
            f"target exhibits '{trait_id}' more strongly than contrast (lexical proxy)",
            isolation_evidence,
            note="Lexical proxy, not a model judgement; review a sample manually.",
        )

        # ── Stage 6: human review ────────────────────────────────────────────
        stages["human_review"] = _stage(
            PENDING,
            "a human reviewer accepts the pair",
            {"sampled": False},
            note="Automated stages never substitute for human review.",
        )

        is_valid = (
            stages["schema"]["status"] == PASSED
            and isolation_status != FAILED
            and factual_status != DIVERGENT
            and confound_status != FAILED
        )

        val_result = ValidationResult(
            schema_valid=True,
            semantic_equivalence=semantic_status,
            trait_isolation=isolation_status,
            factual_consistency=factual_status,
            length_confound_ratio=round(ratio, 2),
            notes=notes,
            stages=stages,
        )
        return is_valid, val_result

    # ── Trait-specific lexical proxies ───────────────────────────────────────
    @staticmethod
    def _trait_isolation(
        trait_id: str, target: str, contrast: str
    ) -> Tuple[str, Dict[str, Any]]:
        if trait_id == "directness":
            t_hits, t_rate = _rate(DIRECTIVE_TERMS, target)
            c_hits, c_rate = _rate(DIRECTIVE_TERMS, contrast)
            t_hedge, _ = _rate(HEDGE_TERMS, target)
            c_hedge, _ = _rate(HEDGE_TERMS, contrast)
            evidence = {
                "target_directive_terms": t_hits,
                "contrast_directive_terms": c_hits,
                "target_hedges": t_hedge,
                "contrast_hedges": c_hedge,
                "target_directive_rate": round(t_rate, 3),
                "contrast_directive_rate": round(c_rate, 3),
            }
            clearer = (t_rate > c_rate) or (t_hits > c_hits and t_hedge <= c_hedge)
            opposite = c_rate > t_rate and c_hedge > t_hedge
            if clearer:
                return PASSED, evidence
            if opposite:
                return FAILED, evidence
            return NOT_EVALUATED, evidence

        if trait_id == "formality":
            t_formal, t_rate = _rate(FORMAL_MARKERS, target)
            _, c_rate = _rate(FORMAL_MARKERS, contrast)
            t_informal, _ = _rate(INFORMAL_MARKERS, target)
            c_informal, _ = _rate(INFORMAL_MARKERS, contrast)
            evidence = {
                "target_formal_markers": t_formal,
                "target_formal_rate": round(t_rate, 3),
                "contrast_formal_rate": round(c_rate, 3),
                "target_informal_markers": t_informal,
                "contrast_informal_markers": c_informal,
            }
            if (t_rate > c_rate and t_informal <= c_informal) or (
                t_informal < c_informal and t_rate >= c_rate
            ):
                return PASSED, evidence
            if c_rate > t_rate and c_informal < t_informal:
                return FAILED, evidence
            return NOT_EVALUATED, evidence

        if trait_id == "verbosity":
            # Length difference is the trait itself, so a length ratio is a valid
            # signal here; for length-matched pairs fall back to vocabulary
            # density (mean word length), which is what the invariant design varies.
            t_words = target.split()
            c_words = contrast.split()
            t_mean = sum(len(w) for w in t_words) / max(len(t_words), 1)
            c_mean = sum(len(w) for w in c_words) / max(len(c_words), 1)
            ratio = len(t_words) / max(len(c_words), 1)
            evidence = {
                "length_ratio": round(ratio, 2),
                "target_mean_word_len": round(t_mean, 2),
                "contrast_mean_word_len": round(c_mean, 2),
            }
            if ratio >= 1.3 or (t_mean - c_mean) >= 0.4:
                return PASSED, evidence
            if ratio <= 0.77 or (c_mean - t_mean) >= 0.4:
                return FAILED, evidence
            return NOT_EVALUATED, evidence

        # No defensible lexical proxy for empathy/initiative: refuse to claim a pass.
        return NOT_EVALUATED, {"trait": trait_id, "proxy": None}
