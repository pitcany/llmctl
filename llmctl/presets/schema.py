"""llmctl preset schema v1."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from llmctl.presets.paths import validate_alias

SCHEMA_VERSION = 1

CANONICAL_QUANTIZATIONS = frozenset(
    {"awq", "gptq", "fp8", "bnb", "none", "gguf", "compressed-tensors"}
)


class PresetSchemaError(ValueError):
    """Raised when a preset YAML does not satisfy the llmctl schema."""


class Model(BaseModel):
    """One configured model preset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alias: str
    served_name: str
    model_id: str
    quantization: str
    vllm_quantization_flag: str
    tensor_parallel_size: int
    #: Physical GPU indexes (CUDA_VISIBLE_DEVICES), one per tensor-parallel
    #: rank. None uses the workload's (or settings') first cards.
    gpus: tuple[int, ...] | None = None
    max_model_len: int

    family: str | None = None
    param_count_b: float | None = None
    #: Catalogue metadata (from the model's config.json); never passed to vLLM.
    architectures: tuple[str, ...] = Field(default_factory=tuple)

    max_num_seqs: int | None = Field(
        default=None,
        description="Maximum concurrent sequences; None falls back to settings.yaml vllm.defaults.",
    )
    max_num_batched_tokens: int | None = Field(
        default=None,
        description=(
            "vLLM --max-num-batched-tokens; None falls back to settings.yaml "
            "vllm.defaults. Hybrid-Mamba models (e.g. qwen3_5_moe) must raise "
            "this above the chunked-prefill default so the Mamba cache "
            "block_size fits inside one prefill batch."
        ),
    )
    gpu_memory_utilization: float | None = Field(
        default=None,
        description="vLLM GPU memory fraction; None falls back to settings.yaml vllm.defaults.",
    )
    kv_cache_dtype: str | None = Field(
        default=None,
        description="vLLM KV cache dtype; None or \"auto\" omits the flag (vLLM picks).",
    )
    dtype: str | None = Field(
        default=None,
        description="vLLM --dtype (VLLM_DTYPE); None lets vLLM pick per model.",
    )
    trust_remote_code: bool | None = Field(
        default=None,
        description=(
            "VLLM_TRUST_REMOTE; None keeps the launcher default, which is ON "
            "(--trust-remote-code). false turns it off."
        ),
    )
    host: str | None = Field(
        default=None,
        description="Bind host; None falls back to settings.yaml vllm.defaults.",
    )
    port: int | None = Field(
        default=None,
        description=(
            "VESTIGIAL — not read by any launch path. The managed-unit port "
            "(managed_units.<role>.default_port) wins on the vllm-tp path and "
            "the scheduler allocates its own port elsewhere, so setting this "
            "changes nothing. Kept only so existing preset files still parse; "
            "omit it in new presets."
        ),
    )

    tool_parser: str | None = None
    reasoning_parser: str | None = None
    extra_args: str | None = Field(
        default=None,
        description=(
            "Free-form extra vLLM CLI flags (e.g. '--enable-expert-parallel'), "
            "appended after the reasoning_parser-derived flag into extra_args."
        ),
    )

    python_root: str | None = Field(
        default=None,
        description=(
            "Python prefix to serve this preset from, for models that "
            "cannot run under the default interpreter (e.g. one needing a "
            "newer vLLM than the deployed env pins). Sets VLLM_PYTHON plus "
            "LD_LIBRARY_PATH/PATH. None uses the caller's environment."
        ),
    )
    spec_config: dict[str, Any] | None = Field(
        default=None,
        description=(
            "vLLM --speculative-config as a mapping, e.g. "
            '{"model": "...", "num_speculative_tokens": 7, '
            '"method": "dflash"}. None disables speculative decoding.'
        ),
    )

    model_ref: str | None = Field(
        default=None,
        description=(
            "Optional Model registry id. When set, the TUI/CLI links "
            "this preset to that registry row explicitly. When unset, "
            "the loader auto-matches via model_id/served_name."
        ),
    )

    tq: bool | None = Field(
        default=None,
        description=(
            "VESTIGIAL: not read at launch. TurboQuant is chosen per launch with "
            "`llmctl run --tq/--no-tq`. Kept so existing YAMLs still validate."
        ),
    )
    #: Extra names for this preset, kept in the YAML for external tooling;
    #: llmctl itself only matches ``alias``. Not a launch input.
    shortcuts: tuple[str, ...] = Field(default_factory=tuple)

    schema_version: int = SCHEMA_VERSION

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as exc:
            raise PresetSchemaError(str(exc)) from exc

    @classmethod
    def model_validate(cls, obj: Any, *args: Any, **kwargs: Any) -> Model:
        try:
            return super().model_validate(obj, *args, **kwargs)
        except ValidationError as exc:
            raise PresetSchemaError(str(exc)) from exc

    @field_validator("alias")
    @classmethod
    def _validate_alias(cls, value: str) -> str:
        try:
            validate_alias(value)
        except ValueError as exc:
            raise PresetSchemaError(str(exc)) from exc
        return value

    @field_validator("shortcuts")
    @classmethod
    def _validate_shortcuts(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for shortcut in value:
            try:
                validate_alias(shortcut)
            except ValueError as exc:
                raise PresetSchemaError(str(exc)) from exc
        return value

    @model_validator(mode="after")
    def _validate_gpus(self) -> Model:
        if self.gpus is not None and (
            len(self.gpus) != self.tensor_parallel_size
            or len(set(self.gpus)) != len(self.gpus)
            or any(g < 0 or g > 0xFFFFFFFF for g in self.gpus)  # Rust reads u32
        ):
            raise ValueError(
                f"gpus must list {self.tensor_parallel_size} distinct GPU index(es), "
                f"one per tensor-parallel rank; got {list(self.gpus)}"
            )
        return self

    @field_validator("quantization")
    @classmethod
    def _validate_quantization(cls, value: str) -> str:
        if value not in CANONICAL_QUANTIZATIONS:
            raise PresetSchemaError(
                f"quantization must be one of {sorted(CANONICAL_QUANTIZATIONS)}; "
                f"got {value!r}"
            )
        return value

    @field_validator("tensor_parallel_size")
    @classmethod
    def _validate_tensor_parallel_size(cls, value: int) -> int:
        if not 1 <= value <= 8:
            raise PresetSchemaError(
                f"tensor_parallel_size must be in 1..8; got {value}"
            )
        return value

    @field_validator("gpu_memory_utilization")
    @classmethod
    def _validate_gpu_memory_utilization(cls, value: float | None) -> float | None:
        if value is None:
            return value
        if not 0.0 < value <= 1.0:
            raise PresetSchemaError(
                f"gpu_memory_utilization must be in (0, 1]; got {value}"
            )
        return value

    @field_validator("max_model_len")
    @classmethod
    def _validate_max_model_len(cls, value: int) -> int:
        if value < 1:
            raise PresetSchemaError(f"max_model_len must be >= 1; got {value}")
        return value

    @field_validator("max_num_seqs")
    @classmethod
    def _validate_max_num_seqs(cls, value: int | None) -> int | None:
        if value is None:
            return value
        if value < 1:
            raise PresetSchemaError(f"max_num_seqs must be >= 1; got {value}")
        return value

    @field_validator("port")
    @classmethod
    def _validate_port(cls, value: int | None) -> int | None:
        if value is None:
            return value
        if value < 1 or value > 65535:
            raise PresetSchemaError(f"port must be in 1..65535; got {value}")
        return value

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: int) -> int:
        if value != SCHEMA_VERSION:
            raise PresetSchemaError(
                f"unsupported schema_version {value}; this build only reads v{SCHEMA_VERSION}"
            )
        return value
