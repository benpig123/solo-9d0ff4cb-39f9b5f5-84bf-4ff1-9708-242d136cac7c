"""Single-step gradient recovery engine.

State machine (all mutations under one lock, in-memory, single-process server):

* A step owns an ordered set of sample ids.
* Every batch is a claim of a subset of those samples by one process.  Batches may
  overlap: an idle process assists by claiming a subset of a slow batch's samples.
* A sample is credited at most once, by the first batch whose report successfully
  covers it.  Credits are immutable.
* Reporting a batch only credits it if *none* of its samples are credited yet.
  If any sample it involves is already credited, the whole report is returned and
  no sample of that batch is newly credited.
* A sample is "missing" while it is uncredited.  Missing samples of an open or
  returned batch can be claimed again at any time, including before the original
  batch reports.
* The step gradient is available only when every sample is credited; it is the
  sample-count-weighted average of the per-batch averages, i.e. each sample
  contributes equal weight.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


class DrillError(Exception):
    """Domain error carrying an HTTP status and a machine-readable code."""

    def __init__(self, status: int, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            body["details"] = self.details
        return body


@dataclass
class Batch:
    batch_id: int
    process_id: str
    sample_ids: list[str]
    source_batch_id: int | None = None
    status: str = "open"  # open | credited | returned
    average_gradient: list[float] | None = None
    credited_sample_ids: list[str] = field(default_factory=list)
    rejection: dict[str, Any] | None = None


@dataclass
class Step:
    step_id: str
    sample_ids: list[str]
    credited: dict[str, dict[str, Any]] = field(default_factory=dict)
    batches: "OrderedDict[int, Batch]" = field(default_factory=OrderedDict)
    capacities: dict[str, int] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    gradient_dim: int | None = None
    next_batch_id: int = 1
    next_event_seq: int = 1

    # -- helpers ------------------------------------------------------------
    def event(self, kind: str, **fields: Any) -> None:
        record = {"seq": self.next_event_seq, "type": kind, **fields}
        self.next_event_seq += 1
        self.events.append(record)

    def missing(self, sample_ids: list[str]) -> list[str]:
        return [sample for sample in sample_ids if sample not in self.credited]

    def all_missing(self) -> list[str]:
        return self.missing(self.sample_ids)

    def is_complete(self) -> bool:
        return len(self.credited) == len(self.sample_ids)

    def batch_view(self, batch: Batch) -> dict[str, Any]:
        return {
            "batch_id": batch.batch_id,
            "process_id": batch.process_id,
            "sample_ids": list(batch.sample_ids),
            "sample_count": len(batch.sample_ids),
            "status": batch.status,
            "source_batch_id": batch.source_batch_id,
            "average_gradient": list(batch.average_gradient)
            if batch.average_gradient is not None
            else None,
            "credited_sample_ids": list(batch.credited_sample_ids),
            "missing_sample_ids": self.missing(batch.sample_ids),
            "rejection": batch.rejection,
        }

    def capacity_view(self, process_id: str) -> dict[str, Any]:
        maximum = self.capacities[process_id]
        outstanding = sum(
            len(self.missing(batch.sample_ids))
            for batch in self.batches.values()
            if batch.process_id == process_id and batch.status == "open"
        )
        return {
            "process_id": process_id,
            "max_samples": maximum,
            "outstanding_uncredited": outstanding,
            "remaining_capacity": max(0, maximum - outstanding),
        }

    def view(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "sample_ids": list(self.sample_ids),
            "sample_count": len(self.sample_ids),
            "credited_count": len(self.credited),
            "credited_sample_ids": [s for s in self.sample_ids if s in self.credited],
            "missing_sample_ids": self.all_missing(),
            "complete": self.is_complete(),
            "expected_gradient_dim": self.gradient_dim,
            "capacities": [
                self.capacity_view(process_id) for process_id in self.capacities
            ],
            "batches": [self.batch_view(batch) for batch in self.batches.values()],
        }


class StepStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._steps: dict[str, Step] = {}

    # -- lookup -------------------------------------------------------------
    def _step(self, step_id: str) -> Step:
        try:
            return self._steps[step_id]
        except KeyError:
            raise DrillError(404, "step_not_found", f"当步 {step_id!r} 不存在") from None

    def _batch(self, step: Step, batch_id: int) -> Batch:
        try:
            return step.batches[batch_id]
        except KeyError:
            raise DrillError(
                404, "batch_not_found", f"批号 {batch_id} 不属于当步 {step.step_id!r}"
            ) from None

    # -- registration -------------------------------------------------------
    def create_step(self, step_id: str | None, sample_ids: list[str]) -> dict[str, Any]:
        with self._lock:
            chosen = step_id or f"step-{uuid.uuid4().hex[:8]}"
            if chosen in self._steps:
                raise DrillError(
                    409, "step_exists", f"当步编号 {chosen!r} 已存在，不能重复登记"
                )
            step = Step(step_id=chosen, sample_ids=list(sample_ids))
            step.event(
                "step_registered",
                sample_ids=list(sample_ids),
                sample_count=len(sample_ids),
            )
            self._steps[chosen] = step
            return step.view()

    def list_steps(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "step_id": step.step_id,
                    "sample_count": len(step.sample_ids),
                    "credited_count": len(step.credited),
                    "complete": step.is_complete(),
                    "batch_count": len(step.batches),
                }
                for step in self._steps.values()
            ]

    def get_step(self, step_id: str) -> dict[str, Any]:
        with self._lock:
            return self._step(step_id).view()

    def get_events(self, step_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._step(step_id).events)

    # -- capacity -----------------------------------------------------------
    def register_capacity(
        self, step_id: str, process_id: str, max_samples: int
    ) -> dict[str, Any]:
        with self._lock:
            step = self._step(step_id)
            step.capacities[process_id] = max_samples
            step.event(
                "capacity_registered",
                process_id=process_id,
                max_samples=max_samples,
            )
            return step.capacity_view(process_id)

    # -- claiming -----------------------------------------------------------
    def claim_batch(
        self, step_id: str, batch_id: int, process_id: str, sample_ids: list[str]
    ) -> dict[str, Any]:
        with self._lock:
            step = self._step(step_id)
            self._assert_batch_id_free(step, batch_id)
            self._assert_known_samples(step, sample_ids)
            credited = [sample for sample in sample_ids if sample in step.credited]
            if credited:
                raise DrillError(
                    409,
                    "samples_already_credited",
                    "批内样本已计入，不能作为新批领取",
                    credited_sample_ids=credited,
                    missing_sample_ids=step.missing(sample_ids),
                )
            batch = Batch(
                batch_id=batch_id,
                process_id=process_id,
                sample_ids=list(sample_ids),
            )
            step.batches[batch_id] = batch
            step.next_batch_id = max(step.next_batch_id, batch_id + 1)
            step.event(
                "batch_claimed",
                batch_id=batch_id,
                process_id=process_id,
                sample_ids=list(sample_ids),
                source_batch_id=None,
            )
            return step.batch_view(batch)

    def assist(
        self,
        step_id: str,
        process_id: str,
        source_batch_id: int,
        count: int | None,
        new_batch_id: int | None,
    ) -> dict[str, Any]:
        with self._lock:
            step = self._step(step_id)
            source = self._batch(step, source_batch_id)
            if process_id not in step.capacities:
                raise DrillError(
                    409,
                    "capacity_required",
                    f"进程 {process_id!r} 尚未报出接单上限",
                )
            view = step.capacity_view(process_id)
            remaining = view["remaining_capacity"]
            if remaining <= 0:
                raise DrillError(
                    409,
                    "capacity_exhausted",
                    f"进程 {process_id!r} 未入账样本已达接单上限",
                    capacity=view,
                )
            available = step.missing(source.sample_ids)
            if not available:
                raise DrillError(
                    409,
                    "nothing_to_assist",
                    f"批 {source_batch_id} 已无未计入样本",
                )
            take = min(remaining, len(available)) if count is None else count
            if count is not None and take > remaining:
                raise DrillError(
                    409,
                    "capacity_exceeded",
                    f"请求补算 {count} 个样本，超过接单剩余量 {remaining}",
                    capacity=view,
                )
            if take > len(available):
                raise DrillError(
                    409,
                    "insufficient_samples",
                    f"批 {source_batch_id} 只剩 {len(available)} 个未计入样本，"
                    f"不足 {take} 个",
                    missing_sample_ids=available,
                )
            # Deterministic: follow the step's canonical sample order.
            chosen = available[:take]
            batch_id = (
                new_batch_id if new_batch_id is not None else step.next_batch_id
            )
            self._assert_batch_id_free(step, batch_id)
            step.next_batch_id = max(step.next_batch_id, batch_id + 1)
            batch = Batch(
                batch_id=batch_id,
                process_id=process_id,
                sample_ids=chosen,
                source_batch_id=source_batch_id,
            )
            step.batches[batch_id] = batch
            step.event(
                "assist_assigned",
                batch_id=batch_id,
                process_id=process_id,
                sample_ids=chosen,
                source_batch_id=source_batch_id,
            )
            return step.batch_view(batch)

    # -- reporting ----------------------------------------------------------
    def report(
        self,
        step_id: str,
        batch_id: int,
        process_id: str,
        average_gradient: list[float],
    ) -> dict[str, Any]:
        with self._lock:
            step = self._step(step_id)
            batch = self._batch(step, batch_id)
            if batch.process_id != process_id:
                raise DrillError(
                    409,
                    "process_mismatch",
                    f"批 {batch_id} 由进程 {batch.process_id!r} 领取，"
                    f"{process_id!r} 不能回报",
                    registered_process_id=batch.process_id,
                )
            if batch.status == "credited":
                raise DrillError(
                    409,
                    "batch_already_credited",
                    f"批 {batch_id} 已入账，不能重复回报",
                    credited_sample_ids=batch.credited_sample_ids,
                )
            if batch.status == "returned":
                raise DrillError(
                    409,
                    "batch_returned",
                    f"批 {batch_id} 已退回，不能重复回报",
                    rejection=batch.rejection,
                )
            # The decisive rule: any already-credited sample poisons the report.
            # It is checked before gradient validation because a returned report
            # never enters the accounting, so its numbers are irrelevant.
            overlapping = [
                sample
                for sample in batch.sample_ids
                if sample in step.credited
            ]
            if overlapping:
                rejection = {
                    "reason": "overlaps_credited_samples",
                    "credited_sample_ids": overlapping,
                    "reported_average_gradient": list(average_gradient),
                    "message": "回报涉及已计入样本，整批退回；已入账样本保持不变",
                }
                batch.status = "returned"
                batch.rejection = rejection
                step.event(
                    "report_returned",
                    batch_id=batch_id,
                    process_id=process_id,
                    sample_ids=list(batch.sample_ids),
                    credited_sample_ids=overlapping,
                )
                return {
                    "accepted": True,
                    "batch": step.batch_view(batch),
                    "credited_sample_ids": [],
                    "credited_count": len(step.credited),
                    "sample_count": len(step.sample_ids),
                    "step_complete": step.is_complete(),
                }
            if step.gradient_dim is not None and len(average_gradient) != step.gradient_dim:
                raise DrillError(
                    422,
                    "gradient_dim_mismatch",
                    f"梯度维度 {len(average_gradient)} 与当步已入账维度 "
                    f"{step.gradient_dim} 不一致",
                    expected_dim=step.gradient_dim,
                )
            # No overlap: credit the whole batch at once.
            for sample in batch.sample_ids:
                step.credited[sample] = {
                    "batch_id": batch_id,
                    "value": list(average_gradient),
                }
            step.gradient_dim = len(average_gradient)
            batch.status = "credited"
            batch.average_gradient = list(average_gradient)
            batch.credited_sample_ids = list(batch.sample_ids)
            step.event(
                "report_credited",
                batch_id=batch_id,
                process_id=process_id,
                sample_ids=list(batch.sample_ids),
            )
            if step.is_complete():
                step.event(
                    "step_complete",
                    sample_count=len(step.sample_ids),
                    batch_ids=sorted(
                        {
                            entry["batch_id"]
                            for entry in step.credited.values()
                        }
                    ),
                )
            return {
                "accepted": True,
                "batch": step.batch_view(batch),
                "credited_sample_ids": list(batch.sample_ids),
                "credited_count": len(step.credited),
                "sample_count": len(step.sample_ids),
                "step_complete": step.is_complete(),
            }

    # -- result -------------------------------------------------------------
    def gradient(self, step_id: str) -> dict[str, Any]:
        with self._lock:
            step = self._step(step_id)
            if not step.is_complete():
                raise DrillError(
                    409,
                    "step_incomplete",
                    "样本尚未收齐，暂不给出当步梯度",
                    credited_count=len(step.credited),
                    sample_count=len(step.sample_ids),
                    missing_sample_ids=step.all_missing(),
                )
            contributions: list[dict[str, Any]] = []
            totals = [0.0] * len(step.credited[step.sample_ids[0]]["value"])
            for batch in step.batches.values():
                if batch.status != "credited":
                    continue
                weight = len(batch.credited_sample_ids)
                values = batch.average_gradient or []
                contributions.append(
                    {
                        "batch_id": batch.batch_id,
                        "process_id": batch.process_id,
                        "sample_count": weight,
                        "average_gradient": list(values),
                    }
                )
                for index, value in enumerate(values):
                    totals[index] += value * weight
            size = len(step.sample_ids)
            merged = [total / size for total in totals]
            return {
                "step_id": step.step_id,
                "sample_count": size,
                "weighting": "per_sample_equal",
                "formula": "sum(batch_average * batch_sample_count) / step_sample_count",
                "average_gradient": merged,
                "batches": contributions,
            }

    # -- validation ---------------------------------------------------------
    @staticmethod
    def _assert_batch_id_free(step: Step, batch_id: int) -> None:
        if batch_id in step.batches:
            raise DrillError(
                409,
                "batch_id_taken",
                f"批号 {batch_id} 已被进程 {step.batches[batch_id].process_id!r} "
                "领取",
            )

    @staticmethod
    def _assert_known_samples(step: Step, sample_ids: list[str]) -> None:
        unknown = [sample for sample in sample_ids if sample not in step.sample_ids]
        if unknown:
            raise DrillError(
                422,
                "unknown_samples",
                "批内含当步之外的样本编号",
                unknown_sample_ids=unknown,
            )
