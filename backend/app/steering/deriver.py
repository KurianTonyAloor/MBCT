"""Activation extraction and contrastive vector derivation engine."""

import torch
from typing import List, Dict, Tuple, Optional
from app.core.types import CalibrationExample, SteeringVectorArtifact
from app.steering.hooks import ActivationHookManager


# The prompt/response boundary is the one thing that decides which activations
# are pooled, so it must come from the *same* encoding the model sees. Encoding
# the prompt on its own and assuming that count is a prefix of
# encode(prompt + "\n" + response) is not safe: BPE merging, whitespace
# handling and special tokens can all shift the boundary by a token, and both
# vectors of a contrastive pair are pooled from the wrong window when it does.
SEPARATOR = "\n"


def _token_ids(tokenizer, text: str, add_special_tokens: bool = True) -> List[int]:
    """Encode text to a flat list of ints, tolerating both tokenizer APIs."""
    enc = tokenizer(text, add_special_tokens=add_special_tokens)
    ids = enc["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(t) for t in ids]


def response_token_span(
    tokenizer,
    prompt: str,
    response: str,
) -> Tuple[List[int], int, int, List[str]]:
    """Tokenize `prompt + separator + response` once and locate the response.

    Returns (full_token_ids, response_start, response_end, notes). `full_token_ids`
    is exactly what the caller must feed the model, so the response mask can
    never drift from the sequence it describes.

    The boundary is the later of two independent lower bounds:

    1. the longest common prefix between the standalone prompt encoding and the
       full encoding -- every token before it is provably prompt content;
    2. the alignment of the separately encoded response against the suffix of the
       full sequence -- this drops the separator token when the response keeps
       its own tokenization in context.

    When the two disagree, a note is emitted rather than silently pooling a
    window that may include prompt tokens.
    """
    full_ids = _token_ids(tokenizer, prompt + SEPARATOR + response)
    if not full_ids:
        raise ValueError("Tokenizer produced an empty sequence for the calibration pair.")

    prompt_ids = _token_ids(tokenizer, prompt)
    resp_ids = _token_ids(tokenizer, response, add_special_tokens=False)

    notes: List[str] = []

    common_prefix = 0
    for prompt_tok, full_tok in zip(prompt_ids, full_ids):
        if prompt_tok != full_tok:
            break
        common_prefix += 1

    # Longest suffix of the full sequence that equals the response encoding.
    suffix_len = 0
    max_k = min(len(resp_ids), len(full_ids) - 1)
    for k in range(max_k, 0, -1):
        if full_ids[-k:] == resp_ids[-k:]:
            suffix_len = k
            break
    suffix_start = len(full_ids) - suffix_len

    start = max(common_prefix, suffix_start)

    if common_prefix < len(prompt_ids):
        # Boundary token merged with the prompt tail; the merged token belongs
        # to both sides, so it is excluded from the pooled window.
        notes.append(
            "Tokenizer shifted the prompt/response boundary "
            f"(prompt encodes to {len(prompt_ids)} tokens, common prefix is "
            f"{common_prefix}); boundary taken from the full sequence encoding."
        )

    if suffix_len == 0:
        notes.append(
            "Response encoding is not a suffix of the combined encoding "
            "(in-context tokenization differs); boundary falls back to the "
            "prompt prefix."
        )

    if start >= len(full_ids):
        raise ValueError("Could not locate any response token in the combined encoding.")
    if len(full_ids) - start < 1:
        raise ValueError("Empty response span; nothing to pool.")
    return full_ids, start, len(full_ids), notes


class VectorDeriver:
    def __init__(self, model, tokenizer, hook_manager: ActivationHookManager):
        self.model = model
        self.tokenizer = tokenizer
        self.hook_manager = hook_manager

    def extract_pair_activations(
        self,
        prompt: str,
        target_resp: str,
        contrast_resp: str,
        target_layers: List[int]
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        """Teacher-forced forward passes extracting response token activations for a single pair.

        The combined conversation is tokenized once; the response mask is built
        from those token ids, never from a separately encoded prompt.
        """
        self.hook_manager.attach_hooks(target_layers)

        def run_pass(response_text: str) -> Dict[int, torch.Tensor]:
            full_ids, resp_start, resp_end, notes = response_token_span(
                self.tokenizer, prompt, response_text
            )
            for note in notes:
                print(f"[VectorDeriver] {note}", flush=True)

            input_ids = torch.tensor(
                [full_ids], dtype=torch.long, device=self.model.device
            )
            attention_mask = torch.ones_like(input_ids)

            self.hook_manager.set_capture_mode(True, token_range=(resp_start, resp_end))
            with torch.no_grad():
                self.model(input_ids=input_ids, attention_mask=attention_mask)

            captured = {k: v.clone() for k, v in self.hook_manager.captured_activations.items()}
            self.hook_manager.set_capture_mode(False)
            return captured

        pos_activations = run_pass(target_resp)
        contrast_activations = run_pass(contrast_resp)
        return pos_activations, contrast_activations

    def derive_trait_vectors(
        self,
        trait_id: str,
        examples: List[CalibrationExample],
        target_layers: Optional[List[int]] = None
    ) -> Dict[int, SteeringVectorArtifact]:
        """Derive mean contrastive steering vectors across all examples for a given trait."""
        num_layers = self.hook_manager.num_layers
        if target_layers is None:
            # Default to mid-to-late transformer layers (30% to 80% depth)
            start_l = int(num_layers * 0.3)
            end_l = max(start_l + 1, int(num_layers * 0.8))
            target_layers = list(range(start_l, end_l))

        diff_sums: Dict[int, torch.Tensor] = {}
        sample_count = 0

        for ex in examples:
            if not ex.validation.schema_valid or ex.validation.trait_isolation == "failed":
                continue

            try:
                pos_acts, cont_acts = self.extract_pair_activations(
                    prompt=ex.user_prompt,
                    target_resp=ex.positive_response,
                    contrast_resp=ex.contrast_response,
                    target_layers=target_layers
                )

                for layer_idx in target_layers:
                    if layer_idx in pos_acts and layer_idx in cont_acts:
                        diff = pos_acts[layer_idx] - cont_acts[layer_idx]  # shape: [1, hidden_size]
                        if layer_idx not in diff_sums:
                            diff_sums[layer_idx] = torch.zeros_like(diff)
                        diff_sums[layer_idx] += diff

                sample_count += 1
            except Exception as e:
                print(f"Warning: Extraction failed on example {ex.example_id}: {e}")

        if sample_count == 0:
            raise RuntimeError(f"No valid examples available to extract vectors for trait '{trait_id}'")

        artifacts: Dict[int, SteeringVectorArtifact] = {}
        for layer_idx, diff_sum in diff_sums.items():
            mean_diff = (diff_sum / sample_count).squeeze(0)  # [hidden_size]
            norm = float(torch.norm(mean_diff, p=2).item())

            # Unit normalized vector
            unit_vector = mean_diff / max(norm, 1e-8)
            vec_list = unit_vector.tolist()

            artifacts[layer_idx] = SteeringVectorArtifact(
                trait_id=trait_id,
                layer_id=layer_idx,
                norm=round(norm, 4),
                sample_count=sample_count,
                vector=vec_list,
                strength_curve={"min_alpha": -3.0, "default_alpha": 1.5, "max_alpha": 3.5}
            )

        return artifacts
