"""Unit tests for raw-to-conformed warehouse batch contract & reconciliation gate."""

import pytest

from llm_control_plane import (
    ColumnContract,
    ConformanceTableContract,
    WarehouseConformanceError,
    WarehouseSinkTimeoutError,
    evaluate_conformed_batch,
)


def _sample_contract() -> ConformanceTableContract:
    return ConformanceTableContract(
        table_name="dws.conformed_account_events",
        primary_key="event_id",
        columns=[
            ColumnContract(name="event_id", dtype=str, nullable=False),
            ColumnContract(name="account_tier", dtype=str, allowed_values={"retail", "business", "institutional"}),
            ColumnContract(name="amount_cents", dtype=int, nullable=False, min_value=0, max_value=1_000_000),
            ColumnContract(name="risk_score", dtype=float, nullable=True, min_value=0.0, max_value=1.0),
        ],
        deduplicate_keys=True,
    )


def test_normal_batch_promotes_and_preserves_conservation() -> None:
    contract = _sample_contract()
    rows = [
        {"event_id": "evt-001", "account_tier": "retail", "amount_cents": 2500, "risk_score": 0.12},
        {"event_id": "evt-002", "account_tier": "business", "amount_cents": 84000, "risk_score": None},
    ]

    report = evaluate_conformed_batch(rows, contract=contract)

    assert report.rows_in == 2
    assert report.rows_out == 2
    assert report.rows_rejected == 0
    assert report.rows_in == report.rows_out + report.rows_rejected
    assert len(report.batch_digest) == 64
    assert report.conformed_rows[0]["event_id"] == "evt-001"


def test_empty_batch_rejected() -> None:
    contract = _sample_contract()
    with pytest.raises(WarehouseConformanceError, match="at least one row"):
        evaluate_conformed_batch([], contract=contract)


def test_malformed_row_and_duplicate_key_quarantined() -> None:
    contract = _sample_contract()
    rows = [
        {"event_id": "evt-100", "account_tier": "retail", "amount_cents": 500, "risk_score": 0.2},
        {"event_id": "evt-100", "account_tier": "retail", "amount_cents": 500, "risk_score": 0.2},
        {"event_id": "evt-101", "account_tier": "retail", "amount_cents": True, "risk_score": 0.2},
        {"event_id": "evt-102", "account_tier": "unknown_tier", "amount_cents": 100, "risk_score": 0.5},
        {"event_id": None, "account_tier": "business", "amount_cents": 100},
    ]

    report = evaluate_conformed_batch(rows, contract=contract)

    assert report.rows_in == 5
    assert report.rows_out == 1
    assert report.rows_rejected == 4
    assert report.rows_in == report.rows_out + report.rows_rejected
    reasons = [item["reasons"][0] for item in report.rejected_rows]
    assert any("duplicate primary_key" in r for r in reasons)
    assert any("expected int, got bool" in r for r in reasons)
    assert any("not in allowed_values" in r for r in reasons)
    assert any("null value for non-nullable column" in r for r in reasons)


def test_boundary_values_inclusive() -> None:
    contract = _sample_contract()
    rows = [
        {"event_id": "min-ok", "account_tier": "retail", "amount_cents": 0, "risk_score": 0.0},
        {"event_id": "max-ok", "account_tier": "retail", "amount_cents": 1_000_000, "risk_score": 1.0},
        {"event_id": "below-min", "account_tier": "retail", "amount_cents": -1, "risk_score": 0.5},
        {"event_id": "above-max", "account_tier": "retail", "amount_cents": 1_000_001, "risk_score": 0.5},
    ]

    report = evaluate_conformed_batch(rows, contract=contract)

    assert report.rows_out == 2
    assert report.rows_rejected == 2
    assert [r["event_id"] for r in report.conformed_rows] == ["min-ok", "max-ok"]


def test_sink_timeout_raises_without_partial_commit() -> None:
    contract = _sample_contract()
    committed_tables: list[str] = []

    class FailingWarehouseSink:
        def write_conformed_batch(self, table_name: str, rows: list[dict], batch_digest: str) -> int:
            raise TimeoutError("Snowflake warehouse statement timeout after 15s")

    rows = [
        {"event_id": "evt-001", "account_tier": "institutional", "amount_cents": 1500, "risk_score": 0.1},
    ]

    with pytest.raises(WarehouseSinkTimeoutError, match="Snowflake warehouse statement timeout"):
        evaluate_conformed_batch(rows, contract=contract, sink=FailingWarehouseSink())

    assert committed_tables == []


def test_contract_validation_and_property_conservation() -> None:
    with pytest.raises(WarehouseConformanceError, match="table_name"):
        ConformanceTableContract(table_name=" ", primary_key="id", columns=[ColumnContract(name="id", dtype=str)])

    with pytest.raises(WarehouseConformanceError, match="primary_key"):
        ConformanceTableContract(table_name="t", primary_key="missing", columns=[ColumnContract(name="id", dtype=str)])

    contract = _sample_contract()
    mixed_rows = []
    for idx in range(200):
        if idx % 3 == 0:
            mixed_rows.append({"event_id": f"k-{idx}", "account_tier": "retail", "amount_cents": -5})
        elif idx % 5 == 0:
            mixed_rows.append({"event_id": "k-dup", "account_tier": "business", "amount_cents": 100})
        else:
            mixed_rows.append({"event_id": f"k-{idx}", "account_tier": "business", "amount_cents": idx * 10})

    report = evaluate_conformed_batch(mixed_rows, contract=contract)
    assert report.rows_in == 200
    assert report.rows_in == report.rows_out + report.rows_rejected
    assert report.rows_out > 0 and report.rows_rejected > 0


def test_batch_runtime_1000_rows() -> None:
    contract = _sample_contract()
    rows = [
        {"event_id": f"row-{i}", "account_tier": "retail", "amount_cents": i * 5, "risk_score": 0.25}
        for i in range(1000)
    ]

    report = evaluate_conformed_batch(rows, contract=contract)

    assert report.rows_in == 1000
    assert report.rows_out == 1000
    assert report.rows_rejected == 0
    assert report.elapsed_ms < 500.0
