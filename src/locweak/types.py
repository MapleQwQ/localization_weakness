"""Shared data contracts for localization, editing, and evaluation."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EditRequest:
    id: str
    task: str
    prompt: str
    target: str = ""
    original_target: str = ""
    subject: str = ""
    generalization_prompts: tuple[str, ...] = ()
    locality: tuple[tuple[str, str], ...] = ()
    clean_prompt: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CostRecord:
    time_s: float = 0.0
    peak_vram_bytes: int = 0
    forward_passes: int = 0
    backward_passes: int = 0


@dataclass
class LocalizationResult:
    method: str
    selected_layers: tuple[int, ...]
    selected_neurons: dict[int, tuple[int, ...]] = field(default_factory=dict)
    per_layer_scores: dict[int, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    cost: CostRecord = field(default_factory=CostRecord)
    request_id: str | None = None

    @property
    def loc_time_s(self) -> float:
        return self.cost.time_s


@dataclass(frozen=True)
class EditMetrics:
    eff: float | None
    gen: float | None
    loc_reg: float | None
    gen_reg_k: float | None
    gen_reg_c: float | None
    gen_reg: float | None
    h_score: float | None

    def as_columns(self) -> dict[str, float | None]:
        return dict(zip(
            ("Eff", "Gen", "Loc-Reg", "Gen-Reg-K", "Gen-Reg-C", "Gen-Reg", "H-Score"),
            (self.eff, self.gen, self.loc_reg, self.gen_reg_k, self.gen_reg_c,
             self.gen_reg, self.h_score),
        ))


@dataclass(frozen=True)
class DiagnosticRecord:
    score_effect_rho: float | None = None
    score_gen_rho: float | None = None
    score_locality_rho: float | None = None
    top_20_hit: bool | None = None
    delta_swap: float | None = None
    avoidable_loc_damage: float | None = None
    avoidable_gen_damage: float | None = None
    agreement: float | None = None
    loc_time_s: float | None = None
    cost_ratio: float | None = None


@dataclass
class EditRecord:
    method: str
    param_names: tuple[str, ...]
    config: dict[str, Any]
    cost: CostRecord
    delta_l2: float = 0.0
    weight_restored: bool = False
