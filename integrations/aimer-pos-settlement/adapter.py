"""Adapter integrating aimer-pos-settlement commerce rules with llm-control-plane agent tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


class POSSettlementAdapter:
    """Evaluates catalog orders against aimer-pos-settlement regulatory rules and formats agent context."""

    def __init__(self, packs_dir: Optional[Path] = None):
        if packs_dir is None:
            # Default to local fixture packs directory
            self.packs_dir = Path(__file__).parent / "fixtures" / "packs"
        else:
            self.packs_dir = Path(packs_dir)

    def load_country_rules(self, country: str) -> Dict[str, Any]:
        """Loads country-specific tax, fee, and settlement limits from rule pack file."""
        code = country.strip().lower()
        pack_file = self.packs_dir / code / "rules.json"
        if not pack_file.exists():
            raise ValueError(f"No rule pack found for country '{country}' at {pack_file}")

        with open(pack_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def calculate_settlement(self, order: Dict[str, Any]) -> Dict[str, Any]:
        """Calculates itemized subtotal, taxes, payment processor fees, and statutory compliance status."""
        country = order.get("country", "us").lower()
        pack = self.load_country_rules(country)
        rules = pack.get("rules", [])

        # Extract rules
        tax_rate = 0.0
        tax_rule_id = None
        card_fee_rate = 0.0
        fee_rule_id = None
        cash_limit_cents = None
        limit_rule_id = None

        for r in rules:
            dec = r.get("decision")
            if dec == "restaurant_gst_rate":
                tax_rate = float(r.get("rate", 0.0))
                tax_rule_id = r.get("id")
            elif dec == "payment_processor_fee" and r.get("method") == "card":
                card_fee_rate = float(r.get("fee_rate", 0.0))
                fee_rule_id = r.get("id")
            elif dec == "cash_transaction_limit":
                cash_limit_cents = int(r.get("max_single_cash_receipt_cents", 0))
                limit_rule_id = r.get("id")

        items = order.get("items", [])
        subtotal_cents = sum(item.get("amount_cents", 0) for item in items)
        taxable_subtotal = sum(item.get("amount_cents", 0) for item in items if item.get("taxable", True))

        tax_cents = int(round(taxable_subtotal * tax_rate))
        method = order.get("payment_method", "card").lower()

        fee_cents = 0
        compliance_flags = []
        rules_applied = []

        if tax_rule_id:
            rules_applied.append(tax_rule_id)

        if method == "card":
            fee_cents = int(round(subtotal_cents * card_fee_rate))
            if fee_rule_id:
                rules_applied.append(fee_rule_id)
        elif method == "cash" and cash_limit_cents is not None:
            if limit_rule_id:
                rules_applied.append(limit_rule_id)
            if subtotal_cents > cash_limit_cents:
                compliance_flags.append(
                    f"Order amount ${subtotal_cents/100:.2f} exceeds statutory single cash transaction ceiling "
                    f"${cash_limit_cents/100:.2f} under {limit_rule_id}."
                )

        total_settled_cents = subtotal_cents + tax_cents + fee_cents

        agent_context = self.generate_agent_prompt_context({
            "order_id": order.get("order_id", "unknown"),
            "country": country,
            "currency": pack.get("currency", "USD"),
            "subtotal_cents": subtotal_cents,
            "tax_cents": tax_cents,
            "tax_rate": tax_rate,
            "fee_cents": fee_cents,
            "total_settled_cents": total_settled_cents,
            "rules_applied": rules_applied,
            "compliance_flags": compliance_flags
        })

        return {
            "order_id": order.get("order_id", "unknown"),
            "country": country,
            "currency": pack.get("currency", "USD"),
            "subtotal_cents": subtotal_cents,
            "tax_cents": tax_cents,
            "tax_rate": tax_rate,
            "fee_cents": fee_cents,
            "total_settled_cents": total_settled_cents,
            "rules_applied": rules_applied,
            "compliance_flags": compliance_flags,
            "agent_context": agent_context
        }

    def generate_agent_prompt_context(self, settlement: Dict[str, Any]) -> str:
        """Formats calculated settlement metrics into structured context for LLM agents."""
        cur = settlement.get("currency", "USD")
        lines = [
            "[Commerce Settlement Summary]",
            f"Order ID: {settlement.get('order_id')}",
            f"Country: {settlement.get('country', '').upper()} ({cur})",
            f"Subtotal: {settlement.get('subtotal_cents', 0) / 100:.2f} {cur}",
            f"Tax ({settlement.get('tax_rate', 0.0) * 100:.2f}%): {settlement.get('tax_cents', 0) / 100:.2f} {cur}",
            f"Processing Fees: {settlement.get('fee_cents', 0) / 100:.2f} {cur}",
            f"Total Settled: {settlement.get('total_settled_cents', 0) / 100:.2f} {cur}",
            f"Rules Applied: {', '.join(settlement.get('rules_applied', []))}"
        ]
        flags = settlement.get("compliance_flags", [])
        if flags:
            lines.append(f"Compliance Alerts: {'; '.join(flags)}")
        return "\n".join(lines)
