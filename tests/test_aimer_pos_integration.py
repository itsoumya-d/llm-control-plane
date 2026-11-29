"""Integration tests for aimer-pos-settlement adapter."""

import importlib.util
import json
from pathlib import Path

import pytest

# Load adapter dynamically from integrations/aimer-pos-settlement
adapter_path = Path(__file__).parent.parent / "integrations" / "aimer-pos-settlement" / "adapter.py"
spec = importlib.util.spec_from_file_location("aimer_pos_adapter", adapter_path)
aimer_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aimer_module)
POSSettlementAdapter = aimer_module.POSSettlementAdapter


@pytest.fixture
def adapter():
    packs_dir = Path(__file__).parent.parent / "integrations" / "aimer-pos-settlement" / "fixtures" / "packs"
    return POSSettlementAdapter(packs_dir=packs_dir)


def test_adapter_loads_country_pack_rules(adapter):
    """Verifies that rule pack for 'us' loads correct sales tax and cash limits."""
    rules = adapter.load_country_rules("us")
    assert rules["country"] == "us"
    assert rules["currency"] == "USD"
    rule_ids = [r["id"] for r in rules["rules"]]
    assert "us-sales-tax-benchmark" in rule_ids
    assert "us-irs-form-8300-cash-threshold" in rule_ids
    assert "us-card-processing-fee" in rule_ids


def test_adapter_computes_settlement_with_tax_and_fees(adapter):
    """Calculates 8.25% sales tax and 2.2% card fee on a $100 order."""
    order = {
        "order_id": "ord_101",
        "country": "us",
        "items": [
            {"id": "item_1", "amount_cents": 5000, "taxable": True},
            {"id": "item_2", "amount_cents": 5000, "taxable": True}
        ],
        "payment_method": "card"
    }
    settlement = adapter.calculate_settlement(order)
    assert settlement["subtotal_cents"] == 10000
    # 8.25% of $100 = $8.25 (825 cents)
    assert settlement["tax_cents"] == 825
    # 2.2% of $100 = $2.20 (220 cents)
    assert settlement["fee_cents"] == 220
    # Total = 10000 + 825 + 220 = 11045 cents ($110.45)
    assert settlement["total_settled_cents"] == 11045
    assert len(settlement["compliance_flags"]) == 0


def test_adapter_flags_cash_transaction_limit_exceeded(adapter):
    """Flags cash transactions exceeding the IRS Form 8300 statutory ceiling ($10,000)."""
    order = {
        "order_id": "ord_cash_over",
        "country": "us",
        "items": [
            {"id": "item_bulk", "amount_cents": 1200000, "taxable": True} # $12,000
        ],
        "payment_method": "cash"
    }
    settlement = adapter.calculate_settlement(order)
    assert len(settlement["compliance_flags"]) == 1
    assert "exceeds statutory single cash transaction ceiling" in settlement["compliance_flags"][0]
    assert "us-irs-form-8300-cash-threshold" in settlement["compliance_flags"][0]


def test_adapter_generates_agent_context_string(adapter):
    """Verifies that structured prompt context contains all itemized values for agent reasoning."""
    order_fixture = (
        Path(__file__).parent.parent
        / "integrations"
        / "aimer-pos-settlement"
        / "fixtures"
        / "sample_order.json"
    )
    with open(order_fixture, "r", encoding="utf-8") as f:
        order = json.load(f)

    settlement = adapter.calculate_settlement(order)
    context = settlement["agent_context"]

    assert "[Commerce Settlement Summary]" in context
    assert "Order ID: ord_882194" in context
    assert "Country: US (USD)" in context
    assert "Subtotal: 100.00 USD" in context
    assert "Tax (8.25%): 8.25 USD" in context
    assert "Processing Fees: 2.20 USD" in context
    assert "Total Settled: 110.45 USD" in context


def test_adapter_handles_missing_pack_gracefully(adapter):
    """Unknown or unsupported country raises a clear ValueError without crashing."""
    order = {
        "order_id": "ord_unknown",
        "country": "xy",
        "items": [{"id": "item_1", "amount_cents": 1000, "taxable": True}]
    }
    with pytest.raises(ValueError, match="No rule pack found for country 'xy'"):
        adapter.calculate_settlement(order)


def test_adapter_zero_amount_order_boundary(adapter):
    """Order with zero items or zero amount calculates cleanly with 0 taxes and fees."""
    order = {
        "order_id": "ord_zero",
        "country": "us",
        "items": [],
        "payment_method": "card"
    }
    settlement = adapter.calculate_settlement(order)
    assert settlement["subtotal_cents"] == 0
    assert settlement["tax_cents"] == 0
    assert settlement["fee_cents"] == 0
    assert settlement["total_settled_cents"] == 0
    assert "Subtotal: 0.00 USD" in settlement["agent_context"]
