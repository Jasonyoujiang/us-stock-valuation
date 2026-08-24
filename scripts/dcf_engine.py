#!/usr/bin/env python3
"""Deterministic multi-scenario FCFF DCF calculator.

Input and output are JSON. All monetary amounts must use the same unit and all
rates must be decimals. This helper performs valuation arithmetic; it does not
choose assumptions or decide whether FCFF is appropriate for a company.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def require_number(obj: dict[str, Any], key: str) -> float:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def validate_rate(value: float, name: str, low: float = -1.0, high: float = 1.0) -> None:
    if not low <= value < high:
        raise ValueError(f"{name}={value} is outside the expected decimal range [{low}, {high})")


def value_scenario(
    scenario_name: str,
    scenario: dict[str, Any],
    shared: dict[str, float],
) -> dict[str, Any]:
    wacc = require_number(scenario, "wacc")
    terminal_growth = require_number(scenario, "terminal_growth")
    terminal_roic = require_number(scenario, "terminal_roic")
    validate_rate(wacc, f"{scenario_name}.wacc", 0.0, 1.0)
    validate_rate(terminal_growth, f"{scenario_name}.terminal_growth", -0.2, 0.2)
    validate_rate(terminal_roic, f"{scenario_name}.terminal_roic", 0.0, 1.0)
    if wacc <= 0:
        raise ValueError(f"{scenario_name}: wacc must be positive")
    if terminal_roic <= 0:
        raise ValueError(f"{scenario_name}: terminal_roic must be positive")
    if wacc <= terminal_growth:
        raise ValueError(f"{scenario_name}: wacc must exceed terminal_growth")
    if terminal_roic <= terminal_growth:
        raise ValueError(f"{scenario_name}: terminal_roic must exceed terminal_growth")

    forecast = scenario.get("forecast")
    if not isinstance(forecast, list) or not forecast:
        raise ValueError(f"{scenario_name}.forecast must be a non-empty list")

    rows: list[dict[str, float | int]] = []
    pv_explicit = 0.0
    previous_year: int | None = None
    for period, raw_row in enumerate(forecast, start=1):
        if not isinstance(raw_row, dict):
            raise ValueError(f"{scenario_name}.forecast[{period - 1}] must be an object")
        year_raw = raw_row.get("year")
        if isinstance(year_raw, bool) or not isinstance(year_raw, int):
            raise ValueError(f"{scenario_name}.forecast[{period - 1}].year must be an integer")
        if previous_year is not None and year_raw != previous_year + 1:
            raise ValueError(f"{scenario_name}: forecast years must be consecutive")
        previous_year = year_raw

        revenue = require_number(raw_row, "revenue")
        ebit_margin = require_number(raw_row, "ebit_margin")
        tax_rate = require_number(raw_row, "tax_rate")
        reinvestment = require_number(raw_row, "reinvestment")
        if revenue <= 0:
            raise ValueError(f"{scenario_name}.{year_raw}: revenue must be positive")
        validate_rate(ebit_margin, f"{scenario_name}.{year_raw}.ebit_margin", -1.0, 1.0)
        validate_rate(tax_rate, f"{scenario_name}.{year_raw}.tax_rate", 0.0, 0.7)

        ebit = revenue * ebit_margin
        nopat = ebit * (1.0 - tax_rate)
        fcff = nopat - reinvestment
        discount_factor = (1.0 + wacc) ** period
        pv_fcff = fcff / discount_factor
        pv_explicit += pv_fcff
        rows.append(
            {
                "year": year_raw,
                "revenue": revenue,
                "ebit_margin": ebit_margin,
                "ebit": ebit,
                "tax_rate": tax_rate,
                "nopat": nopat,
                "reinvestment": reinvestment,
                "fcff": fcff,
                "discount_factor": discount_factor,
                "pv_fcff": pv_fcff,
            }
        )

    last_nopat = float(rows[-1]["nopat"])
    terminal_reinvestment_rate = terminal_growth / terminal_roic
    terminal_nopat = last_nopat * (1.0 + terminal_growth)
    terminal_fcff = terminal_nopat * (1.0 - terminal_reinvestment_rate)
    terminal_value = terminal_fcff / (wacc - terminal_growth)
    pv_terminal = terminal_value / ((1.0 + wacc) ** len(rows))
    enterprise_value = pv_explicit + pv_terminal
    equity_value = (
        enterprise_value
        - shared["net_debt"]
        - shared["minority_interest"]
        + shared["non_operating_assets"]
    )
    per_share = equity_value / shared["diluted_shares"]
    terminal_value_share = pv_terminal / enterprise_value if enterprise_value else None
    current_price = shared.get("current_price")
    upside = per_share / current_price - 1.0 if current_price and current_price > 0 else None

    warnings: list[str] = []
    if terminal_value_share is not None and terminal_value_share > 0.75:
        warnings.append("Terminal value exceeds 75% of enterprise value; widen sensitivity and lower confidence if assumptions are fragile.")
    if any(float(row["fcff"]) < 0 for row in rows):
        warnings.append("At least one explicit forecast year has negative FCFF.")
    if equity_value <= 0:
        warnings.append("Calculated equity value is non-positive under this scenario.")

    return {
        "scenario": scenario_name,
        "wacc": wacc,
        "terminal_growth": terminal_growth,
        "terminal_roic": terminal_roic,
        "terminal_reinvestment_rate": terminal_reinvestment_rate,
        "forecast": rows,
        "pv_explicit_fcff": pv_explicit,
        "terminal_fcff": terminal_fcff,
        "terminal_value_at_horizon": terminal_value,
        "pv_terminal_value": pv_terminal,
        "terminal_value_share": terminal_value_share,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "per_share_value": per_share,
        "current_price": current_price,
        "upside_downside": upside,
        "warnings": warnings,
    }


def run_model(data: dict[str, Any]) -> dict[str, Any]:
    diluted_shares = require_number(data, "diluted_shares")
    if diluted_shares <= 0:
        raise ValueError("diluted_shares must be positive")
    shared = {
        "net_debt": require_number(data, "net_debt"),
        "non_operating_assets": float(data.get("non_operating_assets", 0.0)),
        "minority_interest": float(data.get("minority_interest", 0.0)),
        "diluted_shares": diluted_shares,
    }
    for key in ("non_operating_assets", "minority_interest"):
        if not math.isfinite(shared[key]):
            raise ValueError(f"{key} must be finite")

    current_price = data.get("current_price")
    if current_price is not None:
        if isinstance(current_price, bool) or not isinstance(current_price, (int, float)):
            raise ValueError("current_price must be numeric when provided")
        shared["current_price"] = float(current_price)

    scenarios = data.get("scenarios")
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError("scenarios must be a non-empty object")

    results = []
    for name, scenario in scenarios.items():
        if not isinstance(name, str) or not isinstance(scenario, dict):
            raise ValueError("each scenario must have a string name and object value")
        results.append(value_scenario(name, scenario, shared))

    return {
        "company": data.get("company"),
        "valuation_date": data.get("valuation_date"),
        "units": data.get("units", "consistent monetary units"),
        "shared_inputs": shared,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to the input JSON")
    parser.add_argument("--output", type=Path, help="Optional output JSON path")
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("top-level JSON value must be an object")
    result = run_model(data)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
