"""End-to-end tests for the single-step recompute drill.

Run:  PYTHONPATH=. python -m pytest -q
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app, store


@pytest.fixture(autouse=True)
def fresh_store():
    store.__init__()
    yield


@pytest.fixture
def client():
    return TestClient(app)


def report(client, step, batch_id, process_id, gradient):
    return client.post(
        f"/steps/{step}/batches/{batch_id}/report",
        json={"process_id": process_id, "average_gradient": gradient},
    )


def test_assist_first_then_slow_report_returns_whole_batch(client):
    samples = ["s1", "s2", "s3", "s4", "s5", "s6"]
    step = "assist-first"
    assert client.post(
        "/steps", json={"step_id": step, "sample_ids": samples}
    ).status_code == 201
    # slow process takes the slow batch with all 6 samples
    assert client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 1, "process_id": "slow", "sample_ids": samples},
    ).status_code == 201
    # idle process declares capacity 3 and assists with the first 3 samples
    assert client.post(
        f"/steps/{step}/capacity",
        json={"process_id": "idle", "max_samples": 3},
    ).status_code == 200
    assist = client.post(
        f"/steps/{step}/assist",
        json={"process_id": "idle", "source_batch_id": 1},
    )
    assert assist.status_code == 201, assist.text
    assert assist.json()["batch_id"] == 2
    assert assist.json()["sample_ids"] == ["s1", "s2", "s3"]
    assert assist.json()["source_batch_id"] == 1

    # assist lands first -> 3 credited, slow batch still outstanding
    first = report(client, step, 2, "idle", [10, 20])
    assert first.status_code == 200, first.text
    assert first.json()["credited_sample_ids"] == ["s1", "s2", "s3"]
    assert first.json()["step_complete"] is False

    # slow batch reports all 6 -> overlaps credited samples -> whole batch returned
    second = report(client, step, 1, "slow", [1, 2])
    body = second.json()
    assert second.status_code == 200, second.text
    assert body["batch"]["status"] == "returned"
    assert body["batch"]["rejection"]["credited_sample_ids"] == ["s1", "s2", "s3"]
    assert body["credited_sample_ids"] == []
    assert body["credited_count"] == 3
    # returned batch keeps the still-missing samples
    assert body["batch"]["missing_sample_ids"] == ["s4", "s5", "s6"]

    # a returned batch cannot report again
    again = report(client, step, 1, "slow", [1, 2])
    assert again.status_code == 409
    assert again.json()["detail"]["code"] == "batch_returned"

    # idle has no outstanding uncredited samples, so it can take the rest now
    reclaim = client.post(
        f"/steps/{step}/assist",
        json={"process_id": "idle", "source_batch_id": 1, "count": 3, "new_batch_id": 3},
    )
    assert reclaim.status_code == 201, reclaim.text
    assert reclaim.json()["sample_ids"] == ["s4", "s5", "s6"]

    # gradient refused until complete
    blocked = client.get(f"/steps/{step}/gradient")
    assert blocked.status_code == 409
    assert blocked.json()["detail"]["details"]["missing_sample_ids"] == [
        "s4",
        "s5",
        "s6",
    ]

    done = report(client, step, 3, "idle", [30, 60])
    assert done.status_code == 200
    assert done.json()["step_complete"] is True

    result = client.get(f"/steps/{step}/gradient")
    assert result.status_code == 200
    grad = result.json()
    # (3*[10,20] + 3*[30,60]) / 6
    assert grad["average_gradient"] == [20.0, 40.0]
    assert grad["weighting"] == "per_sample_equal"
    assert [b["batch_id"] for b in grad["batches"]] == [2, 3]


def test_slow_first_then_assist_report_returns_assist(client):
    samples = ["x1", "x2", "x3", "x4"]
    step = "slow-first"
    client.post("/steps", json={"step_id": step, "sample_ids": samples})
    client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 1, "process_id": "slow", "sample_ids": samples},
    )
    client.post(
        f"/steps/{step}/capacity",
        json={"process_id": "idle", "max_samples": 4},
    )
    assist = client.post(
        f"/steps/{step}/assist",
        json={"process_id": "idle", "source_batch_id": 1, "count": 2},
    )
    assert assist.status_code == 201, assist.text
    assert assist.json()["sample_ids"] == ["x1", "x2"]

    # original batch lands first with all 4 samples -> whole step complete
    first = report(client, step, 1, "slow", [4, 8, 12, 16])
    assert first.status_code == 200
    assert first.json()["step_complete"] is True

    # assist batch now overlaps credited samples -> whole report returned
    second = report(client, step, assist.json()["batch_id"], "idle", [7, 9])
    body = second.json()
    assert second.status_code == 200
    assert body["batch"]["status"] == "returned"
    assert body["credited_sample_ids"] == []
    assert body["credited_count"] == 4

    grad = client.get(f"/steps/{step}/gradient").json()
    assert grad["average_gradient"] == [4.0, 8.0, 12.0, 16.0]
    assert [b["batch_id"] for b in grad["batches"]] == [1]


def test_no_partial_credit_within_returned_batch(client):
    """A report touching one credited sample credits none of its fresh samples."""
    samples = ["a", "b", "c"]
    step = "poison"
    client.post("/steps", json={"step_id": step, "sample_ids": samples})
    client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 1, "process_id": "p1", "sample_ids": ["a"]},
    )
    client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 2, "process_id": "p2", "sample_ids": ["a", "b", "c"]},
    )
    report(client, step, 1, "p1", [2.0, 0.0])
    out = report(client, step, 2, "p2", [1.0, 2.0, 3.0])
    assert out.status_code == 200
    assert out.json()["batch"]["status"] == "returned"
    assert out.json()["batch"]["missing_sample_ids"] == ["b", "c"]
    state = client.get(f"/steps/{step}").json()
    assert state["credited_sample_ids"] == ["a"]
    assert state["missing_sample_ids"] == ["b", "c"]

    # the fresh samples from the returned batch can be claimed again
    reclaim = client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 3, "process_id": "p3", "sample_ids": ["b", "c"]},
    )
    assert reclaim.status_code == 201, reclaim.text
    done = report(client, step, 3, "p3", [6.0, 9.0])
    assert done.json()["step_complete"] is True
    grad = client.get(f"/steps/{step}/gradient").json()
    # a: weight 1 -> [2, 0]; b+c: avg [6, 9] weight 2 -> [12, 18]; /3
    assert grad["average_gradient"] == [14.0 / 3, 6.0]


def test_capacity_limit_enforced(client):
    step = "cap"
    client.post("/steps", json={"step_id": step, "sample_ids": ["s1", "s2", "s3"]})
    client.post(
        f"/steps/{step}/capacity", json={"process_id": "idle", "max_samples": 2}
    )
    client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 1, "process_id": "slow", "sample_ids": ["s1", "s2", "s3"]},
    )
    over = client.post(
        f"/steps/{step}/assist",
        json={"process_id": "idle", "source_batch_id": 1, "count": 3},
    )
    assert over.status_code == 409
    assert over.json()["detail"]["code"] == "capacity_exceeded"
    ok = client.post(
        f"/steps/{step}/assist",
        json={"process_id": "idle", "source_batch_id": 1, "count": 2},
    )
    assert ok.status_code == 201
    assert client.get(f"/steps/{step}").json()["capacities"][0] == {
        "process_id": "idle",
        "max_samples": 2,
        "outstanding_uncredited": 2,
        "remaining_capacity": 0,
    }


def test_duplicate_batch_and_unknown_samples_rejected(client):
    step = "guards"
    client.post("/steps", json={"step_id": step, "sample_ids": ["s1"]})
    client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 1, "process_id": "p", "sample_ids": ["s1"]},
    )
    dup = client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 1, "process_id": "q", "sample_ids": ["s1"]},
    )
    assert dup.status_code == 409
    assert dup.json()["detail"]["code"] == "batch_id_taken"
    unknown = client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 2, "process_id": "q", "sample_ids": ["nope"]},
    )
    assert unknown.status_code == 422
    assert unknown.json()["detail"]["code"] == "unknown_samples"


def test_events_replay_both_orders(client):
    step = "events"
    client.post("/steps", json={"step_id": step, "sample_ids": ["s1", "s2"]})
    client.post(
        f"/steps/{step}/capacity", json={"process_id": "idle", "max_samples": 1}
    )
    client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 1, "process_id": "slow", "sample_ids": ["s1", "s2"]},
    )
    client.post(
        f"/steps/{step}/assist",
        json={"process_id": "idle", "source_batch_id": 1, "count": 1},
    )
    report(client, step, 2, "idle", [3.0])
    client.post(
        f"/steps/{step}/batches/claim",
        json={"batch_id": 3, "process_id": "slow", "sample_ids": ["s2"]},
    )
    report(client, step, 3, "slow", [5.0])
    kinds = [e["type"] for e in client.get(f"/steps/{step}/events").json()]
    assert kinds == [
        "step_registered",
        "capacity_registered",
        "batch_claimed",
        "assist_assigned",
        "report_credited",
        "batch_claimed",
        "report_credited",
        "step_complete",
    ]
    grad = client.get(f"/steps/{step}/gradient").json()
    assert grad["average_gradient"] == [4.0]
