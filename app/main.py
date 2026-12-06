"""FastAPI app for the single-step slow-batch assistance drill.

Run locally:  uvicorn app.main:app --reload
Docs:         http://localhost:8000/docs
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .engine import DrillError, StepStore
from .schemas import (
    AssistRequest,
    BatchClaimRequest,
    BatchView,
    CapacityRequest,
    CapacityView,
    HealthView,
    ReportAccepted,
    ReportRequest,
    StepCreateRequest,
    StepResult,
    StepSummary,
    StepView,
)

store = StepStore()

DESCRIPTION = """
## 单步补算演练

训练时若某批样本算得慢，会拖住整步。本演练在**单步**范围内模拟故障转移：

1. `POST /steps` 登记当步全部样本编号（以及已领批次的登记入口）。
2. 各进程用 `POST /steps/{step_id}/batches/claim` 登记自己领到的批。
3. 空闲进程用 `POST /steps/{step_id}/capacity` 报出**接单上限**（未入账样本总数上限）。
4. 空闲进程用 `POST /steps/{step_id}/assist` 从慢批领一部分样本补算；
   **原批仍可回报**。补算批与原批样本可以重叠。
5. 进程用 `POST /steps/{step_id}/batches/{batch_id}/report` 按批号报批内平均梯度。

### 入账与退回规则

- 一个样本最多被一个批**先到先得**地计入，入账后不可撤销。
- 回报只要涉及**任何一个已计入样本**，该次回报**整批退回**（不部分计入），
  批状态变为 `returned`；其中仍未计入的样本可再次被领取。
- 补算先入账后，即使原批还没回报，原批中仍缺的样本也能重新领取。
- 当步全部样本收齐后，`GET /steps/{step_id}/gradient` 返回按**样本等权**的梯度：
  `sum(批内平均 × 批样本数) / 当步样本数`。

所有状态保存在内存中，供演练使用。
"""

app = FastAPI(
    title="单步补算演练 / Single-Step Recompute Drill",
    description=DESCRIPTION,
    version="1.0.0",
    docs_url="/docs",
)


@app.exception_handler(DrillError)
async def drill_error_handler(_: Request, exc: DrillError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"detail": exc.payload()})


@app.get("/health", response_model=HealthView, tags=["运维"])
def health() -> dict[str, Any]:
    """健康检查。"""
    return {"status": "ok"}


@app.post(
    "/steps",
    response_model=StepView,
    status_code=201,
    tags=["步"],
    summary="登记当步样本编号",
)
def create_step(body: StepCreateRequest) -> dict[str, Any]:
    """登记当步的样本编号，返回该步当前状态（此时还没有批次）。"""
    return store.create_step(body.step_id, body.sample_ids)


@app.get(
    "/steps",
    response_model=list[StepSummary],
    tags=["步"],
    summary="列出所有已登记的步",
)
def list_steps() -> list[dict[str, Any]]:
    return store.list_steps()


@app.get(
    "/steps/{step_id}",
    response_model=StepView,
    tags=["步"],
    summary="查看当步：样本、批次、进程接单上限、缺失样本",
)
def get_step(step_id: str) -> dict[str, Any]:
    return store.get_step(step_id)


@app.post(
    "/steps/{step_id}/capacity",
    response_model=CapacityView,
    tags=["进程"],
    summary="空闲进程报出接单上限",
)
def register_capacity(step_id: str, body: CapacityRequest) -> dict[str, Any]:
    """登记某进程可承接的未入账样本总数上限；可重复登记覆盖旧值。"""
    return store.register_capacity(step_id, body.process_id, body.max_samples)


@app.post(
    "/steps/{step_id}/batches/claim",
    response_model=BatchView,
    status_code=201,
    tags=["批次"],
    summary="进程登记已领的批次",
)
def claim_batch(step_id: str, body: BatchClaimRequest) -> dict[str, Any]:
    """登记某进程领到的批次：批号全局唯一，批内样本属于当步且尚未入账。"""
    return store.claim_batch(step_id, body.batch_id, body.process_id, body.sample_ids)


@app.post(
    "/steps/{step_id}/assist",
    response_model=BatchView,
    status_code=201,
    tags=["批次"],
    summary="空闲进程从慢批领一部分样本补算",
)
def assist(step_id: str, body: AssistRequest) -> dict[str, Any]:
    """从慢批未入账样本里领取一部分作为新批；原批保持不变，仍可回报。

    - 领取数不超过该进程的接单剩余量；`count` 省略时自动取较小者。
    - 新批可显式指定 `new_batch_id`，省略则由服务端分配。
    - 补算批与原批样本重叠，谁先回报且未撞上已入账样本，谁先入账。
    """
    return store.assist(
        step_id,
        body.process_id,
        body.source_batch_id,
        body.count,
        body.new_batch_id,
    )


@app.post(
    "/steps/{step_id}/batches/{batch_id}/report",
    response_model=ReportAccepted,
    tags=["批次"],
    summary="按批号回报批内平均梯度（整批入账或整批退回）",
)
def report(
    step_id: str, batch_id: int, body: ReportRequest
) -> dict[str, Any]:
    """以批内平均梯度回报。

    只要批内有一个样本已被其他批计入，本次回报整批退回，不产生任何新入账；
    否则整批样本一次性入账。重复回报已入账/已退回的批会被拒绝。
    """
    return store.report(step_id, batch_id, body.process_id, body.average_gradient)


@app.get(
    "/steps/{step_id}/gradient",
    response_model=StepResult,
    tags=["结果"],
    summary="收齐后给出按样本等权的当步梯度",
)
def gradient(step_id: str) -> dict[str, Any]:
    """当步样本全部入账后才返回；否则 409 并列出缺失样本。"""
    return store.gradient(step_id)


@app.get(
    "/steps/{step_id}/events",
    tags=["审计"],
    summary="当步事件流水",
)
def events(step_id: str) -> list[dict[str, Any]]:
    """按发生顺序返回登记、领取、补算、入账、退回、收齐等事件。"""
    return store.get_events(step_id)
