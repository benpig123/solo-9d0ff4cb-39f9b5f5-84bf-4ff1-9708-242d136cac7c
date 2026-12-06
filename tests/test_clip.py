"""Tests for clipped-gradient publication and shard reads.

Run:  PYTHONPATH=. python -m pytest -q
"""

from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from app.main import app, store
from app.engine import StepStore


@pytest.fixture(autouse=True)
def fresh_store():
    store.__init__()
    yield


@pytest.fixture
def client():
    return TestClient(app)


def setup_complete_step(client, step, sample_ids, batches, process_gradient):
    """Register a step, claim one batch per sample group and report each."""
    client.post("/steps", json={"step_id": step, "sample_ids": sample_ids})
    for batch_id, samples in batches:
        resp = client.post(
            f"/steps/{step}/batches/claim",
            json={
                "batch_id": batch_id,
                "process_id": f"p{batch_id}",
                "sample_ids": samples,
            },
        )
        assert resp.status_code == 201, resp.text
    for batch_id, gradient in process_gradient:
        resp = client.post(
            f"/steps/{step}/batches/{batch_id}/report",
            json={"process_id": f"p{batch_id}", "average_gradient": gradient},
        )
        assert resp.status_code == 200, resp.text


def publish(client, step, max_norm):
    return client.post(f"/steps/{step}/gradient/clip/publish", json={"max_norm": max_norm})


def read_shard(client, step, start, end):
    return client.get(
        f"/steps/{step}/gradient/clip/shards", params={"start": start, "end": end}
    )


def test_clip_across_shards_uses_whole_vector_norm(client):
    # Two batches credit one sample each with a different vector.  Per-sample
    # equal merge gives [3, 4, 0] -> norm 5.  With bound 2.5 every component
    # must shrink by the same 0.5, including the zero one.
    setup_complete_step(
        client,
        "cross-shard",
        ["s1", "s2"],
        batches=[(1, ["s1"]), (2, ["s2"])],
        process_gradient=[(1, [6.0, 8.0, 0.0]), (2, [0.0, 0.0, 0.0])],
    )
    # unclipped interface still reports the raw merged value
    raw = client.get("/steps/cross-shard/gradient")
    assert raw.status_code == 200
    assert raw.json()["average_gradient"] == [3.0, 4.0, 0.0]

    out = publish(client, "cross-shard", 2.5)
    assert out.status_code == 200, out.text
    body = out.json()
    assert body["reused"] is False
    assert body["clipped"] is True
    assert body["gradient_dim"] == 3
    assert body["gradient_norm"] == pytest.approx(5.0)
    assert body["scale_factor"] == pytest.approx(0.5)
    assert body["gradient"] == pytest.approx([1.5, 2.0, 0.0])

    # Three processes read disjoint left-closed/right-open shards.
    shards = [read_shard(client, "cross-shard", 0, 1), read_shard(client, "cross-shard", 1, 2), read_shard(client, "cross-shard", 2, 3)]
    assert [s.status_code for s in shards] == [200, 200, 200]
    values = [s.json()["values"] for s in shards]
    assert values[0] == pytest.approx([1.5])
    assert values[1] == pytest.approx([2.0])
    assert values[2] == pytest.approx([0.0])
    assert [s.json()["publication_id"] for s in shards] == [body["publication_id"]] * 3
    assert [s.json()["scale_factor"] for s in shards] == [0.5] * 3

    # stitched shards equal the published vector, and scaled shards recombine to
    # the raw merged vector.
    assert sum(values, []) == pytest.approx(body["gradient"])
    raw_values = [v / body["scale_factor"] for v in sum(values, [])]
    assert raw_values == pytest.approx([3.0, 4.0, 0.0])

    # a single shard may span several components but never cross the bounds
    whole = read_shard(client, "cross-shard", 0, 3)
    assert whole.json()["values"] == pytest.approx([1.5, 2.0, 0.0])
    assert whole.json()["length"] == 3


def test_below_bound_is_published_unclipped(client):
    setup_complete_step(
        client, "within", ["s1"], batches=[(1, ["s1"])], process_gradient=[(1, [3.0, 4.0])]
    )
    out = publish(client, "within", 5.0)
    assert out.status_code == 200
    body = out.json()
    assert body["clipped"] is False
    assert body["gradient_norm"] == pytest.approx(5.0)
    assert body["scale_factor"] == 1.0
    assert body["gradient"] == pytest.approx([3.0, 4.0])
    assert read_shard(client, "within", 0, 2).json()["values"] == pytest.approx(
        [3.0, 4.0]
    )


def test_publish_requires_complete_step(client):
    client.post("/steps", json={"step_id": "partial", "sample_ids": ["s1", "s2"]})
    client.post(
        "/steps/partial/batches/claim",
        json={"batch_id": 1, "process_id": "p1", "sample_ids": ["s1"]},
    )
    client.post(
        "/steps/partial/batches/1/report",
        json={"process_id": "p1", "average_gradient": [1.0]},
    )
    denied = publish(client, "partial", 1.0)
    assert denied.status_code == 409
    assert denied.json()["detail"]["code"] == "step_incomplete"
    assert denied.json()["detail"]["details"]["missing_sample_ids"] == ["s2"]
    # nothing was published, so no shard is readable
    assert read_shard(client, "partial", 0, 1).status_code == 409
    assert store.get_step("partial")["clip"] is None


def test_non_finite_gradient_cannot_be_published(client):
    setup_complete_step(
        client,
        "huge",
        ["s1", "s2"],
        batches=[(1, ["s1"]), (2, ["s2"])],
        process_gradient=[(1, [1e308]), (2, [1e308])],
    )
    response = publish(client, "huge", 1.0)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "non_finite_gradient"
    assert read_shard(client, "huge", 0, 1).status_code == 409
    # a failed publish leaves the step unpublished; retry after failure is open
    assert store.get_step("huge")["clip"] is None


def test_non_finite_report_rejected(client):
    client.post("/steps", json={"step_id": "nan", "sample_ids": ["s1"]})
    client.post(
        "/steps/nan/batches/claim",
        json={"batch_id": 1, "process_id": "p", "sample_ids": ["s1"]},
    )
    body = '{"process_id": "p", "average_gradient": [NaN]}'
    resp = client.post(
        "/steps/nan/batches/1/report",
        content=body,
        headers={"content-type": "application/json"},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "non_finite_value"


def test_repeat_same_bound_reuses_and_different_bound_conflicts(client):
    setup_complete_step(
        client,
        "fixed",
        ["s1"],
        batches=[(1, ["s1"])],
        process_gradient=[(1, [3.0, 4.0])],
    )
    first = publish(client, "fixed", 2.0)
    assert first.status_code == 200
    body = first.json()
    assert body["gradient"] == pytest.approx([1.2, 1.6])
    assert body["reused"] is False

    again = publish(client, "fixed", 2.0)
    assert again.status_code == 200
    reused = again.json()
    assert reused["reused"] is True
    assert reused["publication_id"] == body["publication_id"]
    assert reused["gradient_norm"] == pytest.approx(5.0)  # original norm, not recomputed
    assert reused["scale_factor"] == pytest.approx(0.4)
    assert reused["gradient"] == pytest.approx([1.2, 1.6])

    conflict = publish(client, "fixed", 3.0)
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "clip_conflict"
    assert conflict.json()["detail"]["details"]["published_max_norm"] == 2.0
    # the published shard view is unchanged by the conflicting attempt
    shard = read_shard(client, "fixed", 1, 2).json()
    assert shard["publication_id"] == body["publication_id"]
    assert shard["values"] == pytest.approx([1.6])

    kinds = [e["type"] for e in client.get("/steps/fixed/events").json()]
    assert kinds.count("clip_published") == 1


def test_invalid_bounds_and_shard_ranges_rejected(client):
    setup_complete_step(
        client,
        "ranges",
        ["s1"],
        batches=[(1, ["s1"])],
        process_gradient=[(1, [1.0, 0.0, 0.0])],
    )
    for bad in (0, -1.0):
        assert publish(client, "ranges", bad).status_code == 422
    assert read_shard(client, "ranges", 0, 1).status_code == 409  # not published yet

    assert publish(client, "ranges", 1.0).status_code == 200
    for start, end, code in [
        (0, 0, "invalid_shard_range"),  # empty interval
        (2, 1, "invalid_shard_range"),  # reversed
        (-1, 1, "invalid_shard_range"),  # negative start
        (0, 4, "invalid_shard_range"),  # past the dimension
        (3, 4, "invalid_shard_range"),  # start at/over the dimension
    ]:
        resp = read_shard(client, "ranges", start, end)
        assert resp.status_code == 422, resp.text
        assert resp.json()["detail"]["code"] == code
        assert resp.json()["detail"]["details"]["gradient_dim"] == 3

    missing = client.get("/steps/nope/gradient/clip/shards", params={"start": 0, "end": 1})
    assert missing.status_code == 404


def test_clip_is_per_step(client):
    for step, gradient in (("a", [1.0, 1.0]), ("b", [100.0])):
        setup_complete_step(
            client, step, ["s1"], batches=[(1, ["s1"])], process_gradient=[(1, gradient)]
        )
    assert publish(client, "a", 2.0).json()["gradient"] == pytest.approx([1.0, 1.0])
    b = publish(client, "b", 50.0).json()
    assert b["clipped"] is True
    assert b["gradient"] == pytest.approx([50.0])
    # a shard reader for one step sees only that step's publication
    assert read_shard(client, "a", 0, 2).json()["values"] == pytest.approx([1.0, 1.0])
    assert read_shard(client, "b", 0, 1).json()["values"] == pytest.approx([50.0])


def _complete_step(engine: StepStore, step_id: str, sample_ids: list[str], gradient: list[float]) -> None:
    engine.create_step(step_id, sample_ids)
    engine.claim_batch(step_id, 1, "p", sample_ids)
    engine.report(step_id, 1, "p", gradient)


def _race_publishes(engine: StepStore, step_id: str, bounds: list[float]):
    barrier = threading.Barrier(len(bounds))
    outcomes: list[tuple[float, int, str, dict | None]] = []

    def worker(bound: float) -> None:
        barrier.wait()
        try:
            result = engine.publish_clip(step_id, bound)
            outcomes.append((bound, 200, "ok", result))
        except Exception as exc:  # noqa: BLE001 - inspect DrillError fields
            outcomes.append((bound, getattr(exc, "status", 500), getattr(exc, "code", "?"), None))

    threads = [threading.Thread(target=worker, args=(bound,)) for bound in bounds]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return outcomes


def test_concurrent_same_bound_publishes_share_one_publication():
    engine = StepStore()
    _complete_step(engine, "race", ["s1"], [3.0, 4.0])
    outcomes = _race_publishes(engine, "race", [2.0] * 8)

    assert len(outcomes) == 8
    assert all(status == 200 for _, status, _, _ in outcomes), outcomes
    first_publishes = [result for _, _, _, result in outcomes if not result["reused"]]
    assert len(first_publishes) == 1, outcomes
    winner = first_publishes[0]
    publication_ids = {result["publication_id"] for _, _, _, result in outcomes}
    assert publication_ids == {winner["publication_id"]}
    assert all(
        result["gradient"] == pytest.approx([1.2, 1.6])
        for _, _, _, result in outcomes
    )
    state = engine.get_step("race")
    assert state["clip"]["publication_id"] == winner["publication_id"]
    assert state["clip"]["max_norm"] == 2.0
    events = engine.get_events("race")
    assert [e["type"] for e in events].count("clip_published") == 1


def test_concurrent_mixed_bounds_settle_on_one_winner():
    engine = StepStore()
    _complete_step(engine, "race", ["s1"], [3.0, 4.0])
    bounds = [1.0, 2.0, 3.0, 5.0, 1.0, 2.0, 3.0, 5.0]
    outcomes = _race_publishes(engine, "race", bounds)

    winners = [(bound, result) for bound, status, _, result in outcomes if status == 200 and not result["reused"]]
    assert len(winners) == 1, outcomes
    winner_bound, winner = winners[0]

    for bound, status, code, result in outcomes:
        if status == 200:
            # same bound as the winner -> reuse of the very same publication
            assert bound == winner_bound, outcomes
            assert result["publication_id"] == winner["publication_id"]
            if not result["reused"]:
                assert result is not None
        else:
            # every loser tried a different bound and conflicted
            assert code == "clip_conflict", outcomes
            assert bound != winner_bound

    state = engine.get_step("race")
    assert state["clip"]["publication_id"] == winner["publication_id"]
    assert state["clip"]["max_norm"] == winner_bound
    scale = winner_bound / 5.0
    stitched = []
    for index in range(len(winner["gradient"])):
        stitched.extend(engine.read_shard("race", index, index + 1)["values"])
    assert stitched == pytest.approx(winner["gradient"])
    assert stitched == pytest.approx([3.0 * scale, 4.0 * scale])


def test_publish_on_one_step_does_not_block_other_steps(monkeypatch):
    """The norm/clip work happens under only step A's lock.

    A slow merged-gradient snapshot for step A (simulated with a sleep) must not
    hold up another step's claim/report, nor block a publish of step B.
    """
    from app.engine import Step, StepStore

    engine = StepStore()
    _complete_step(engine, "slow", ["s1"], [3.0, 4.0])
    _complete_step(engine, "other", ["t1"], [7.0])

    real_merged = Step.merged_gradient
    started = threading.Event()
    release = threading.Event()

    def slow_merged(self):
        if self.step_id == "slow":
            started.set()
            release.wait(timeout=10)
        return real_merged(self)

    monkeypatch.setattr(Step, "merged_gradient", slow_merged)

    published: list[dict] = []

    def publish_slow():
        published.append(engine.publish_clip("slow", 1.0))

    thread = threading.Thread(target=publish_slow)
    thread.start()
    assert started.wait(timeout=10)

    # While step A is mid-computation, step B still reports and publishes.
    other = engine.publish_clip("other", 10.0)
    assert other["clipped"] is False
    assert engine.get_step("other")["clip"]["publication_id"] == other["publication_id"]

    release.set()
    thread.join(timeout=10)
    assert len(published) == 1
    assert published[0]["max_norm"] == 1.0


def test_report_progresses_during_publish(client):
    """A second training step can claim and report while step A publishes."""
    setup_complete_step(
        client,
        "big",
        ["s1", "s2"],
        batches=[(1, ["s1"]), (2, ["s2"])],
        process_gradient=[(1, [1e308]), (2, [1e308])],
    )
    client.post("/steps", json={"step_id": "other", "sample_ids": ["t1"]})
    client.post(
        "/steps/other/batches/claim",
        json={"batch_id": 1, "process_id": "q", "sample_ids": ["t1"]},
    )

    done = threading.Event()

    def publish_big():
        publish(client, "big", 1.0)
        done.set()

    thread = threading.Thread(target=publish_big)
    thread.start()
    resp = client.post(
        "/steps/other/batches/1/report",
        json={"process_id": "q", "average_gradient": [7.0]},
    )
    assert resp.status_code == 200
    assert resp.json()["step_complete"] is True
    thread.join(timeout=10)
    assert done.is_set()

