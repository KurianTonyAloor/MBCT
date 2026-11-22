"""Regression tests for the critical findings in the code review.

Runs without a model download: tokenizer, model and hook manager are stubs.
    cd backend && python -m unittest discover -s tests -v
"""

import os
import re
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from app.core.types import (
    CompiledSteeringPlan,
    ModelCalibrationProfile,
    UniversalBehaviourProfile,
)
from app.dataset.validator import DatasetValidator
from app.memory.store import ExternalMemoryStore
from app.profiles.compiler import _cosine, _norm
from app.profiles.compiler import PersonalityCompiler
from app.steering.compatibility import CompatibilityValidator
from app.steering.controller import SteeringController
from app.steering.deriver import response_token_span


# ── Stubs ────────────────────────────────────────────────────────────────────
class FakeEncoding(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    """Whitespace tokenizer with a real vocabulary, enough to expose boundary bugs."""

    name_or_path = "fake-tokenizer"
    eos_token_id = 0
    pad_token_id = 0
    vocab_size = 1000

    def __init__(self):
        self._vocab = {}
        self._rev = {}

    def _split(self, text):
        return re.findall(r"\S+|\s+", text)

    def _id(self, token):
        if token not in self._vocab:
            new_id = len(self._vocab) + 1
            self._vocab[token] = new_id
            self._rev[new_id] = token
        return self._vocab[token]

    def __call__(self, text, add_special_tokens=True, return_tensors=None):
        ids = [self._id(t) for t in self._split(text)]
        if add_special_tokens:
            ids.insert(0, self._id("<s>"))
        if return_tensors == "pt":
            return FakeEncoding({"input_ids": torch.tensor([ids], dtype=torch.long)})
        return {"input_ids": ids}

    def get_vocab(self):
        return dict(self._vocab)

    def decode(self, ids, skip_special_tokens=True):
        parts = []
        for token_id in ids:
            token = self._rev.get(int(token_id), "")
            if skip_special_tokens and token == "<s>":
                continue
            parts.append(token)
        return "".join(parts)


class MergingTokenizer(FakeTokenizer):
    """Merges a word with the following newline, as BPE frequently does."""

    def _split(self, text):
        merged = []
        for token in super()._split(text):
            if merged and token == "\n" and merged[-1].isalpha():
                merged[-1] = merged[-1] + token
            else:
                merged.append(token)
        return merged


class FakeConfig:
    hidden_size = 8
    num_hidden_layers = 4


class FakeModel:
    config = FakeConfig()
    dtype = torch.float32
    device = "cpu"

    def parameters(self):
        return iter([torch.zeros(2)])


class FakePhiModel(FakeModel):
    pass


class FakeHookManager:
    def __init__(self, num_layers=4, layer_path="model.layers"):
        self.num_layers = num_layers
        self.layer_module_path = layer_path
        self.steering_enabled = False
        self.configured = {}

    def attach_hooks(self, target_layers=None):
        pass

    def configure_steering(self, steering_vectors, multipliers, enabled=True):
        self.configured = dict(steering_vectors)
        self.steering_enabled = enabled

    def set_steering_enabled(self, enabled):
        self.steering_enabled = enabled


class RecordingModel(FakeModel):
    """Records which plan was active when generate() ran."""

    def __init__(self):
        self.seen = []
        self.controller = None

    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=4, **kwargs):
        plan = self.controller.current_plan
        self.seen.append((max_new_tokens, plan.plan_id if plan else None))
        time.sleep(0.05)
        filler = torch.zeros((1, max_new_tokens), dtype=torch.long)
        return torch.cat([input_ids, filler], dim=1)


def make_mcp(vectors, fingerprint=None, mcp_id="mcp-test"):
    return ModelCalibrationProfile(
        mcp_id=mcp_id,
        model_id="fake-model",
        model_fingerprint="fake-model",
        fingerprint=fingerprint,
        traits=list(vectors),
        chosen_layers={trait: [1] for trait in vectors},
        vectors={trait: {1: vec} for trait, vec in vectors.items()},
    )


# ── Finding A: response mask token boundary ──────────────────────────────────
class TokenBoundaryTests(unittest.TestCase):
    def test_span_selects_exactly_the_response(self):
        tokenizer = FakeTokenizer()
        prompt = "Should we use a monolith?"
        response = "No. Stay on a modular monolith."

        full_ids, start, end, _ = response_token_span(tokenizer, prompt, response)

        self.assertEqual(end, len(full_ids))
        # The ids the span describes are the ids the caller feeds the model.
        self.assertTrue(start > 0)
        self.assertEqual(tokenizer.decode(full_ids[start:end]), response)

    def test_boundary_shift_is_detected_and_never_pools_prompt_prefix(self):
        tokenizer = MergingTokenizer()
        prompt = "Explain the run"
        response = "ning example is short."

        full_ids, start, _end, notes = response_token_span(tokenizer, prompt, response)

        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        common_prefix = 0
        for prompt_tok, full_tok in zip(prompt_ids, full_ids):
            if prompt_tok != full_tok:
                break
            common_prefix += 1

        # Never pool a token that provably belongs to the prompt.
        self.assertGreaterEqual(start, common_prefix)
        # The merge is reported rather than silently mis-pooling.
        self.assertTrue(any("boundary" in note for note in notes), notes)


# ── Finding C: orthogonalization of three or more traits ────────────────────
class OrthogonalizationTests(unittest.TestCase):
    def test_three_traits_are_mutually_orthogonal(self):
        mcp = make_mcp({
            "directness": [1.0, 0.0, 0.0],
            "formality": [0.9, 0.1, 0.0],
            "verbosity": [0.5, 0.5, 0.5],
        })
        ubp = UniversalBehaviourProfile(
            traits={"directness": 1.0, "formality": 1.0, "verbosity": 1.0}
        )

        plan = PersonalityCompiler.compile(ubp, mcp, num_layers=8)
        ortho = plan.__dict__["_orthogonalized_vecs"]

        d = ortho["directness"][1]
        f = ortho["formality"][1]
        v = ortho["verbosity"][1]

        for a, b in ((d, f), (d, v), (f, v)):
            self.assertLess(abs(_cosine(a, b)), 1e-6)

        # Magnitude is preserved: orthogonalization changes direction only.
        self.assertAlmostEqual(_norm(f), _norm([0.9, 0.1, 0.0]), places=6)
        self.assertAlmostEqual(_norm(v), _norm([0.5, 0.5, 0.5]), places=6)


# ── Finding D: staged validation ────────────────────────────────────────────
class ValidationStageTests(unittest.TestCase):
    def test_contradictory_facts_are_rejected(self):
        record = {
            "scenario": "Pick a port",
            "user_prompt": "Which port should the service listen on?",
            "target_response": "No. Use port 8080 and set the health check to /ready.",
            "contrast_response": "No. Use port 9090 and set the health check to /ready.",
            "invariant_summary": "Both recommend a fixed port and a readiness endpoint.",
        }
        is_valid, result = DatasetValidator.validate_example(record, "directness")

        self.assertFalse(is_valid)
        self.assertEqual(result.factual_consistency, "divergent")
        self.assertIn("factual", result.stages)

    def test_nothing_claims_semantic_equivalence_without_a_judge(self):
        record = {
            "scenario": "Explain 429",
            "user_prompt": "What does HTTP 429 mean?",
            "target_response": "No. HTTP 429 means Too Many Requests: back off and honour Retry-After.",
            "contrast_response": "HTTP 429 is often just a rate limit. You might want to wait a bit.",
            "invariant_summary": "Both identify rate limiting as the cause of a 429.",
        }
        _is_valid, result = DatasetValidator.validate_example(record, "directness")

        self.assertEqual(result.semantic_equivalence, "not_evaluated")
        self.assertEqual(result.stages["human_review"]["status"], "pending")
        self.assertIn("judge_configured", result.stages["semantic"]["evidence"])

    def test_judge_is_used_when_supplied(self):
        record = {
            "scenario": "Explain 429",
            "user_prompt": "What does HTTP 429 mean?",
            "target_response": "No. HTTP 429 means Too Many Requests.",
            "contrast_response": "You might be hitting a rate limit around here somewhere.",
            "invariant_summary": "Both concern rate limiting returning a 429 response.",
        }
        calls = []

        def judge(payload):
            calls.append(payload)
            return {"equivalent": True, "reason": "same claim"}

        _is_valid, result = DatasetValidator.validate_example(record, "directness", judge=judge)
        self.assertEqual(result.semantic_equivalence, "passed")
        self.assertTrue(calls)

    def test_severe_length_imbalance_fails_non_verbosity_traits(self):
        record = {
            "scenario": "Advise",
            "user_prompt": "Should we adopt microservices for a three-person team?",
            "target_response": "No. " + ("Avoid distributed overhead until you have a platform team. " * 8),
            "contrast_response": "Maybe it could work out fine.",
            "invariant_summary": "Both discuss microservice adoption for a small team.",
        }
        is_valid, result = DatasetValidator.validate_example(record, "directness")

        self.assertFalse(is_valid)
        self.assertEqual(result.stages["confounds"]["status"], "failed")

    def test_identical_responses_are_rejected(self):
        record = {
            "scenario": "Same",
            "user_prompt": "Should we use a junction table here?",
            "target_response": "Yes. A junction table is required for many-to-many.",
            "contrast_response": "Yes. A junction table is required for many-to-many.",
            "invariant_summary": "Both require a junction table for the relation.",
        }
        is_valid, result = DatasetValidator.validate_example(record, "directness")

        self.assertFalse(is_valid)
        self.assertEqual(result.stages["semantic"]["status"], "failed")


# ── Finding B: fingerprint binding ──────────────────────────────────────────
class FingerprintTests(unittest.TestCase):
    def test_different_tokenizer_is_incompatible(self):
        hook = FakeHookManager()
        model = FakePhiModel()
        tokenizer_a = FakeTokenizer()
        tokenizer_a("alpha beta gamma")  # give it a vocabulary
        tokenizer_b = FakeTokenizer()
        tokenizer_b("delta epsilon zeta")

        fingerprint = CompatibilityValidator.compute_fingerprint(
            model, tokenizer_a, "fake-model", hook
        )
        mcp = make_mcp({"directness": [0.1] * 8}, fingerprint=fingerprint)

        report = CompatibilityValidator.validate(mcp, model, hook, "fake-model", tokenizer_b)

        self.assertFalse(report.is_compatible)
        self.assertTrue(any("Tokenizer identity" in v for v in report.violations), report.violations)

    def test_matching_fingerprint_is_compatible(self):
        hook = FakeHookManager()
        model = FakePhiModel()
        tokenizer = FakeTokenizer()
        tokenizer("alpha beta gamma")

        fingerprint = CompatibilityValidator.compute_fingerprint(model, tokenizer, "fake-model", hook)
        mcp = make_mcp({"directness": [0.1] * 8}, fingerprint=fingerprint)

        report = CompatibilityValidator.validate(mcp, model, hook, "fake-model", tokenizer)
        self.assertTrue(report.is_compatible, report.violations)

    def test_legacy_mcp_without_fingerprint_is_flagged_not_trusted(self):
        hook = FakeHookManager()
        model = FakePhiModel()
        mcp = make_mcp({"directness": [0.1] * 8}, fingerprint=None)

        report = CompatibilityValidator.validate(mcp, model, hook, "fake-model", FakeTokenizer())
        self.assertTrue(report.is_compatible)
        self.assertEqual(report.status, "needs_validation")
        self.assertTrue(any("legacy fingerprint" in w for w in report.warnings), report.warnings)


# ── Finding E: serialized inference ─────────────────────────────────────────
class ConcurrencyTests(unittest.TestCase):
    def test_concurrent_plan_overrides_do_not_leak(self):
        model = RecordingModel()
        tokenizer = FakeTokenizer()
        hook = FakeHookManager()
        mcp = make_mcp({"directness": [0.3] * 8, "formality": [-0.2] * 8})

        controller = SteeringController(model, tokenizer, hook, model_key="fake-model")
        model.controller = controller

        # Non-neutral standing plan, so "restored" is observable as steering on.
        system_plan = PersonalityCompiler.compile(
            UniversalBehaviourProfile(traits={"directness": 0.8, "formality": 0.5}),
            mcp,
            num_layers=4,
        )
        controller.apply_plan(system_plan, mcp)

        def plan_for(trait_slider):
            return PersonalityCompiler.compile(
                UniversalBehaviourProfile(
                    traits={"directness": trait_slider, "formality": 0.5}
                ),
                mcp,
                num_layers=4,
            )

        plan_a = plan_for(0.9)
        plan_b = plan_for(0.1)
        barrier = threading.Barrier(2)

        def worker(plan, tag):
            barrier.wait()
            controller.generate("hello", max_new_tokens=tag, plan=plan)

        threads = [
            threading.Thread(target=worker, args=(plan_a, 11)),
            threading.Thread(target=worker, args=(plan_b, 22)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        observed = dict(model.seen)
        self.assertEqual(observed[11], plan_a.plan_id)
        self.assertEqual(observed[22], plan_b.plan_id)
        # The standing plan is untouched and steering state restored.
        self.assertEqual(controller.current_plan.plan_id, system_plan.plan_id)
        self.assertTrue(hook.steering_enabled)

    def test_double_apply_does_not_duplicate_warnings(self):
        model = RecordingModel()
        hook = FakeHookManager()
        mcp = make_mcp({"directness": [0.3] * 8})
        controller = SteeringController(model, FakeTokenizer(), hook, model_key="fake-model")
        plan = PersonalityCompiler.compile(
            UniversalBehaviourProfile(traits={"directness": 0.9}), mcp, num_layers=4
        )

        controller.apply_plan(plan, mcp)
        first = len(plan.compatibility_warnings)
        controller.apply_plan(plan, mcp)

        self.assertEqual(len(plan.compatibility_warnings), first)


# ── Memory store: fabricated seeds and owner scoping ────────────────────────
class MemoryStoreTests(unittest.TestCase):
    def test_new_store_starts_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ExternalMemoryStore(artifacts_dir=tmp)
            self.assertEqual(store.memories, {})
            self.assertEqual(store.list_memories(), [])

    def test_retrieval_is_scoped_to_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ExternalMemoryStore(artifacts_dir=tmp)
            store.add_memory(
                content="Our production database is PostgreSQL 16 on AWS RDS.",
                tags=["database"],
                owner_id="alice",
            )

            self.assertEqual(store.retrieve_relevant("database choice", owner_id="bob"), [])
            self.assertEqual(len(store.retrieve_relevant("database choice", owner_id="alice")), 1)

            item = store.list_memories(owner_id="alice")[0]
            self.assertFalse(store.delete_memory(item.memory_id, owner_id="bob"))
            self.assertTrue(store.delete_memory(item.memory_id, owner_id="alice"))


if __name__ == "__main__":
    unittest.main()
