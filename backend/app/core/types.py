"""Core domain types and data models matching the engineering blueprint."""

from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, field_validator
import time


class QualityPreset(str, Enum):
    ECONOMICAL = "economical"
    BALANCED = "balanced"
    HIGH_QUALITY = "high_quality"


class JobState(str, Enum):
    QUEUED = "queued"
    GENERATING_DATASET = "generating_dataset"
    VALIDATING_DATASET = "validating_dataset"
    AWAITING_REVIEW = "awaiting_review"
    EXTRACTING_ACTIVATIONS = "extracting_activations"
    DERIVING_VECTORS = "deriving_vectors"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProviderType(str, Enum):
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    CUSTOM = "custom"


class ProviderConfig(BaseModel):
    provider_id: str = "default-provider"
    provider_type: ProviderType = ProviderType.OLLAMA
    endpoint: str = "http://127.0.0.1:11434"
    model_id: str = "phi3"
    api_key: Optional[str] = None
    custom_headers: Dict[str, str] = Field(default_factory=dict)
    timeout_seconds: int = 60
    created_at: float = Field(default_factory=time.time)
    last_validated_at: Optional[float] = None
    is_valid: bool = False

    def masked_key(self) -> Optional[str]:
        """Return masked API key for safe UI display and telemetry."""
        if not self.api_key:
            return None
        if len(self.api_key) <= 8:
            return "••••••••"
        return f"{self.api_key[:3]}••••••••{self.api_key[-4:]}"


class ModelFingerprint(BaseModel):
    """Detailed cryptographic and architectural signature of a model."""
    model_id: str
    architecture: str
    hidden_size: int
    layer_count: int
    vocab_size: int = 32000
    precision: str = "bfloat16"
    device: str = "cpu"
    revision_hash: Optional[str] = None
    # Identity of everything that can change the meaning of a steering vector.
    # A matching hidden size is not proof of matching activation semantics.
    tokenizer_id: str = ""
    vocab_hash: str = ""
    layer_module_path: str = ""
    extraction_point: str = "decoder_layer_output_residual_stream"
    created_at: float = Field(default_factory=time.time)


class CompatibilityReport(BaseModel):
    """Result of checking an MCP against a model's live runtime."""
    is_compatible: bool
    status: str  # "compatible", "needs_validation", "incompatible"
    target_model: str
    mcp_id: str
    violations: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    reusable: bool = False
    checked_at: float = Field(default_factory=time.time)


class MemoryType(str, Enum):
    FACT = "fact"
    PREFERENCE = "preference"
    EPISODIC = "episodic"


class MemoryProvenance(str, Enum):
    USER = "user"
    INFERRED = "inferred"


class MemoryItem(BaseModel):
    """External memory element stored outside transformer weights."""
    memory_id: str
    owner_id: str = "default-user"
    content: str
    type: MemoryType = MemoryType.FACT
    provenance: MemoryProvenance = MemoryProvenance.USER
    enabled: bool = True
    tags: List[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    score: Optional[float] = None  # Populated during relevance retrieval


class ModelDefinition(BaseModel):
    model_id: str
    revision: str = "default"
    architecture: str
    hidden_size: int
    layer_count: int
    target_layers: List[int]
    device: str = "cpu"
    supports_steering: bool = True


class ValidationResult(BaseModel):
    schema_valid: bool = True
    # Statuses are honest by default: nothing is "passed" until a stage that can
    # actually check it has run. "not_evaluated" means unverified, not fine.
    semantic_equivalence: str = "not_evaluated"
    trait_isolation: str = "pending"
    factual_consistency: str = "not_evaluated"
    length_confound_ratio: float = 1.0
    notes: List[str] = []
    # Per-stage status, criterion and evidence (schema, semantic, factual,
    # confounds, trait_isolation, human_review).
    stages: Dict[str, Any] = Field(default_factory=dict)


class CalibrationExample(BaseModel):
    example_id: str
    trait_id: str
    intensity: float = 0.8
    domain: str = "general"
    scenario: str
    user_prompt: str
    positive_response: str
    contrast_response: str
    invariant_summary: str
    validation: ValidationResult = Field(default_factory=ValidationResult)


class SteeringVectorArtifact(BaseModel):
    trait_id: str
    layer_id: int
    norm: float
    sample_count: int
    # Vector stored as flat list for serialization or referenced via blob
    vector: Optional[List[float]] = None
    strength_curve: Dict[str, float] = Field(default_factory=dict)


class UniversalBehaviourProfile(BaseModel):
    profile_id: str = "default-assistant"
    schema_version: str = "1.0"
    traits: Dict[str, float] = Field(
        default_factory=lambda: {
            "directness": 0.50,
            "formality": 0.50,
            "verbosity": 0.50,
            "empathy": 0.50,
            "initiative": 0.50,
        }
    )
    preferences: Dict[str, bool] = Field(
        default_factory=lambda: {
            "challenge_assumptions": False,
            "proactive_suggestions": False,
        }
    )
    updated_at: float = Field(default_factory=time.time)

    @field_validator("traits")
    @classmethod
    def _slider_bounds(cls, value: Dict[str, float]) -> Dict[str, float]:
        """Slider values are 0.0-1.0; anything outside is rejected at the boundary."""
        for trait_id, slider in value.items():
            try:
                numeric = float(slider)
            except (TypeError, ValueError):
                raise ValueError(f"Trait '{trait_id}' must be numeric.")
            if not 0.0 <= numeric <= 1.0:
                raise ValueError(
                    f"Trait '{trait_id}' must be between 0.0 and 1.0 (got {numeric})."
                )
        return value


class ModelCalibrationProfile(BaseModel):
    mcp_id: str
    model_id: str
    model_fingerprint: str
    # Full computed fingerprint the MCP was calibrated against. Optional so
    # profiles written before fingerprint binding still load (they are flagged).
    fingerprint: Optional[ModelFingerprint] = None
    traits: List[str]
    chosen_layers: Dict[str, List[int]]  # trait_id -> list of layer indices
    vectors: Dict[str, Dict[int, List[float]]]  # trait_id -> layer_id -> vector
    strength_curves: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    evaluation_report: Dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    status: str = "ready"


class CompiledSteeringPlan(BaseModel):
    plan_id: str
    ubp_id: str
    mcp_id: str
    enabled: bool = True
    active_traits: Dict[str, bool] = Field(default_factory=dict)
    resolved_layer_weights: Dict[int, Dict[str, float]] = Field(default_factory=dict)  # layer -> trait -> alpha
    compatibility_warnings: List[str] = Field(default_factory=list)
    compiled_at: float = Field(default_factory=time.time)
