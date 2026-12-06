"""HTTP request/response models shown in /docs."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _ensure_unique(values: list[str]) -> list[str]:
    if any(not value for value in values):
        raise ValueError("样本编号不能为空字符串")
    if len(set(values)) != len(values):
        raise ValueError("样本编号不能重复")
    return values


class StepCreateRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "step_id": "demo-step-assist-first",
                "sample_ids": ["s1", "s2", "s3", "s4", "s5", "s6"],
            }
        }
    )

    step_id: str | None = Field(
        default=None,
        description="当步编号；省略时服务端自动生成，同一步内必须唯一。",
    )
    sample_ids: list[str] = Field(
        min_length=1,
        description="当步全部样本编号，顺序即补算领取时的优先顺序。",
    )

    @field_validator("sample_ids")
    @classmethod
    def samples_unique(cls, value: list[str]) -> list[str]:
        return _ensure_unique(value)


class BatchClaimRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "batch_id": 1,
                "process_id": "slow-worker",
                "sample_ids": ["s1", "s2", "s3", "s4", "s5", "s6"],
            }
        }
    )

    batch_id: int = Field(ge=0, description="步内全局唯一的批号。")
    process_id: str = Field(min_length=1, description="领取该批的进程。")
    sample_ids: list[str] = Field(
        min_length=1, description="该批登记的样本；必须属于当步且尚未入账。"
    )

    @field_validator("sample_ids")
    @classmethod
    def samples_unique(cls, value: list[str]) -> list[str]:
        return _ensure_unique(value)


class CapacityRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"process_id": "idle-worker", "max_samples": 3}}
    )

    process_id: str = Field(min_length=1)
    max_samples: int = Field(
        ge=1,
        description="该进程未入账样本的总上限，补算时不得超过。",
    )


class AssistRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "process_id": "idle-worker",
                "source_batch_id": 1,
                "count": 3,
            }
        }
    )

    process_id: str = Field(min_length=1, description="空闲进程（接单方）。")
    source_batch_id: int = Field(ge=0, description="被补算的慢批批号。")
    count: int | None = Field(
        default=None,
        ge=1,
        description="领取样本数；省略则取“接单上限剩余量”和“可领样本数”的较小者。",
    )
    new_batch_id: int | None = Field(
        default=None,
        ge=0,
        description="补算批的新批号；省略时服务端自动分配。不能被占用。",
    )


class ReportRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "process_id": "slow-worker",
                "average_gradient": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        }
    )

    process_id: str = Field(min_length=1, description="该批的登记进程。")
    average_gradient: list[float] = Field(
        min_length=1, description="该批样本上的批内平均梯度（向量）。"
    )

    @field_validator("average_gradient")
    @classmethod
    def gradient_finite(cls, value: list[float]) -> list[float]:
        if any(not math.isfinite(item) for item in value):
            raise ValueError("梯度分量必须是有限数（不含 NaN/Infinity）")
        return value


class BatchView(BaseModel):
    batch_id: int
    process_id: str
    sample_ids: list[str]
    sample_count: int
    status: str = Field(description="open / credited / returned")
    source_batch_id: int | None
    average_gradient: list[float] | None
    credited_sample_ids: list[str]
    missing_sample_ids: list[str]
    rejection: dict | None


class CapacityView(BaseModel):
    process_id: str
    max_samples: int
    outstanding_uncredited: int
    remaining_capacity: int


class StepView(BaseModel):
    step_id: str
    sample_ids: list[str]
    sample_count: int
    credited_count: int
    credited_sample_ids: list[str]
    missing_sample_ids: list[str]
    complete: bool
    expected_gradient_dim: int | None
    clip: "ClipSummary | None"
    capacities: list[CapacityView]
    batches: list[BatchView]


class StepSummary(BaseModel):
    step_id: str
    sample_count: int
    credited_count: int
    complete: bool
    batch_count: int
    clip_published: bool


class ClipPublishRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"max_norm": 5.0}}
    )

    max_norm: float = Field(
        gt=0,
        description="裁剪上限（整个梯度向量的 L2 范数上界），必须是有限正数。",
    )

    @field_validator("max_norm")
    @classmethod
    def finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("裁剪上限必须是有限正数")
        return value


class ClipSummary(BaseModel):
    publication_id: int
    max_norm: float
    gradient_norm: float = Field(description="裁剪前整个向量的 L2 范数。")
    scale_factor: float = Field(description="超限时所有分量共用的缩小比例。")
    clipped: bool
    gradient_dim: int


class ClipPublicationView(ClipSummary):
    gradient: list[float] = Field(description="发布后（可能已裁剪）的完整梯度。")
    reused: bool = Field(
        description="false 表示首次发布；true 表示同上限重试，沿用原发布。"
    )


class ShardView(BaseModel):
    step_id: str
    publication_id: int
    max_norm: float
    gradient_norm: float = Field(description="裁剪前整个向量的 L2 范数。")
    scale_factor: float = Field(description="超限时所有分量共用的缩小比例。")
    clipped: bool
    gradient_dim: int
    start: int = Field(description="区间左端，含。")
    end: int = Field(description="区间右端，不含。")
    length: int
    values: list[float]


StepView.model_rebuild()


class ReportAccepted(BaseModel):
    accepted: bool = True
    batch: BatchView
    credited_sample_ids: list[str]
    credited_count: int
    sample_count: int
    step_complete: bool


class BatchContribution(BaseModel):
    batch_id: int
    process_id: str
    sample_count: int
    average_gradient: list[float]


class StepResult(BaseModel):
    step_id: str
    sample_count: int
    weighting: str = "per_sample_equal"
    formula: str = "sum(batch_average * batch_sample_count) / step_sample_count"
    average_gradient: list[float]
    batches: list[BatchContribution]


class HealthView(BaseModel):
    status: str
