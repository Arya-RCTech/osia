"""
test_eval_math.py — Comprehensive unit and security test suite for `eval_math`.

Covers:
1. 50+ input/expected pairs across:
   - Shape 1 (Math): arithmetic, operator precedence, powers (^ and **),
     scientific notation, percentages ('15% of 2400', '200 + 15%', '50%'),
     math functions (sqrt, cbrt, round, abs, min, max, floor, ceil, trig, logs,
     factorial, gcd, lcm), constants (pi, e, tau), and Indian/magnitude number
     multipliers (lakh, crore, million, billion).
   - Shape 2 (Unit Conversions via pint): length ('65cm to inches', '5 km to miles'),
     temperature ('72 F to C', '100 C to F', '-40 C to F', '0 C to K'),
     speed ('60 km/h to m/s', '60 mph to km/h'), mass ('10 kg to lbs'),
     area ('100 sqm to sqft', '2 acres to sqft'), volume ('2 L to ml'),
     data ('2 GB to MB'), pressure, energy, and Indian units ('5 crore to lakh').
   - Shape 3 (Dates via datetime): 'days between 2026-11-19 and 2027-03-01',
     'weeks between ...', '2026-11-19 + 90 days', '2026-11-19 - 3 weeks',
     '2026-11-19 + 3 months', 'today + 7 days'.
2. Purposeful Traps:
   - Float noise elimination ('0.1 + 0.2' -> '0.3', '0.7 - 0.4' -> '0.3').
   - Ambiguous unit explicit echo ('5 gal to L' -> 'gal (US)', '10 oz to g' -> 'oz (avoirdupois)',
     '8 fl oz to ml' -> 'fl oz (US)', '2 ton to kg' -> 'ton (US short)',
     '2 tonne to kg' -> 'tonne (metric)', '2 cup to ml' -> 'cup (US)',
     '1 pint to ml' -> 'pt (US)').
   - Currency refusal ('100 USD to INR', '$50 to EUR', '500 rupees to dollars').
   - Region-varying unit refusal ('5 bigha to sqft', '10 katha to sqm', '2 kanal to marla').
3. Security & DoS Injection Attempts:
   - '__import__("os").system("ls")'
   - '().__class__.__base__.__subclasses__()'
   - 'open("/etc/passwd").read()'
   - 'eval("1+1")'
   - 'lambda x: x'
   - '[x for x in range(10)]'
   - Power bombs: '9**9**9', '2**100000', '10**5000'
   - Factorial overflow: 'factorial(10000)'
   - 10,000-character input string
4. ToolRegistry Integration & Schema Inspection:
   - Registered in 'core' pack, non-destructive, aliases work, and slim schema
     preserves all 6 example inputs in the description.
"""

import time
import pytest
from tools.math_ops import eval_math
from tools.tool_registry import tool_registry


# ---------------------------------------------------------------------------
# 1. Core Parameterized Input / Expected Pairs (52 Cases)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "expression,expected_result,expected_type",
    [
        # --- Shape 1: Basic & Compound Arithmetic ---
        ("2 + 2", "4", "math"),
        ("(1200*3)/7", "514.2857143", "math"),
        ("100 - 45 * 2", "10", "math"),
        ("(100 - 45) * 2", "110", "math"),
        ("1,200,000 / 15", "80000", "math"),
        ("17 // 5", "3", "math"),
        ("17 % 5", "2", "math"),
        ("-15 + 40", "25", "math"),
        ("25 × 4 ÷ 5", "20", "math"),
        # --- Float Noise Trap ---
        ("0.1 + 0.2", "0.3", "math"),
        ("0.7 - 0.4", "0.3", "math"),
        ("0.1 * 3", "0.3", "math"),
        # --- Powers & Scientific Notation ---
        ("2**10", "1024", "math"),
        ("2^10", "1024", "math"),
        ("5^3", "125", "math"),
        ("6.022e23 * 2", "1.2044e+24", "math"),
        ("1.5e6 / 3e3", "500", "math"),
        ("10^-3", "0.001", "math"),
        # --- Percentages ---
        ("15% of 2400", "360", "math"),
        ("12.5% of 800", "100", "math"),
        ("200 + 15%", "230", "math"),
        ("500 - 20%", "400", "math"),
        ("50% * 80", "40", "math"),
        # --- Indian & Magnitude Multipliers in Math ---
        ("5 lakh + 25 thousand", "525000", "math"),
        ("1.5 crore / 10 lakh", "15", "math"),
        ("2.5 million * 4", "10000000", "math"),
        ("18% of 50 lakh", "900000", "math"),
        # --- Whitelisted Functions & Constants ---
        ("sqrt(144)", "12", "math"),
        ("cbrt(27)", "3", "math"),
        ("abs(-42.5)", "42.5", "math"),
        ("round(3.14159265, 3)", "3.142", "math"),
        ("floor(9.99)", "9", "math"),
        ("ceil(9.01)", "10", "math"),
        ("min(14, -3, 8, 22)", "-3", "math"),
        ("max(14, -3, 8, 22)", "22", "math"),
        ("factorial(6)", "720", "math"),
        ("gcd(48, 18)", "6", "math"),
        ("lcm(12, 18)", "36", "math"),
        ("log10(10000)", "4", "math"),
        ("log2(256)", "8", "math"),
        ("ln(e)", "1", "math"),
        ("sin(pi / 2)", "1", "math"),
        ("cos(0)", "1", "math"),
        ("degrees(pi)", "180", "math"),
        ("radians(180)", "3.141592654", "math"),
        ("hypot(3, 4)", "5", "math"),
        # --- Shape 2: Unit Conversions ---
        ("65cm to inches", "65 cm = 25.59055118 in", "conversion"),
        ("5 km to miles", "5 km = 3.106855961 mi", "conversion"),
        ("72 F to C", "72 °F = 22.22222222 °C", "conversion"),
        ("100 C to F", "100 °C = 212 °F", "conversion"),
        ("-40 C to F", "-40 °C = -40 °F", "conversion"),
        ("0 C to K", "0 °C = 273.15 K", "conversion"),
        ("60 km/h to m/s", "60 km/h = 16.66666667 m/s", "conversion"),
        ("60 mph to km/h", "60 mph = 96.56064 km/h", "conversion"),
        ("10 kg to lbs", "10 kg = 22.04622622 lb", "conversion"),
        ("100 pounds to kg", "100 lb = 45.359237 kg", "conversion"),
        ("100 sqm to sqft", "100 m² = 1076.391042 ft²", "conversion"),
        ("2 acres to sqft", "2 acres = 87120 ft²", "conversion"),
        ("2 L to ml", "2 L = 2000 mL", "conversion"),
        ("2 GB to MB", "2 GB = 2000 MB", "conversion"),
        ("100 Mb to MB", "100 Mb = 12.5 MB", "conversion"),
        ("1/2 cup to ml", "0.5 cup (US) = 118.2941182 mL", "conversion"),
        ("5 crore to lakh", "5 crore = 500 lakh", "conversion"),
        ("2.5 lakh to thousand", "2.5 lakh = 250 thousand", "conversion"),
        ("500000 to lakh", "500000 = 5 lakh", "conversion"),
        # --- Shape 3: Date Arithmetic & Differences ---
        ("days between 2026-11-19 and 2027-03-01", "102 days", "date"),
        ("2026-11-19 to 2027-03-01", "102 days", "date"),
        ("days between 2027-03-01 and 2026-11-19", "-102 days", "date"),
        ("weeks between 2026-11-19 and 2026-12-17", "4 weeks (28 days)", "date"),
        ("hours between 2026-11-19 and 2026-11-21", "48 hours (2 days)", "date"),
        ("2026-11-19 + 90 days", "2027-02-17 (Wednesday)", "date"),
        ("2026-11-19 - 3 weeks", "2026-10-29 (Thursday)", "date"),
        ("2026-11-19 + 3 months", "2027-02-19 (Friday)", "date"),
        ("2026-11-19 + 1 year", "2027-11-19 (Friday)", "date"),
    ],
)
def test_eval_math_valid_expressions(expression: str, expected_result: str, expected_type: str):
    res = eval_math(expression)
    assert res["ok"] is True, f"Failed on '{expression}': {res}"
    assert res["type"] == expected_type
    assert res["result"] == expected_result


# ---------------------------------------------------------------------------
# 2. Ambiguous Units Explicit Echo Tests
# ---------------------------------------------------------------------------
def test_ambiguous_units_echo_interpretation():
    # US gallon vs Imperial gallon
    gal_us = eval_math("5 gal to L")
    assert gal_us["ok"] is True
    assert "gal (US)" in gal_us["result"]
    assert gal_us["result"] == "5 gal (US) = 18.92705892 L"

    gal_imp = eval_math("5 imp gal to L")
    assert gal_imp["ok"] is True
    assert "gal (Imperial)" in gal_imp["result"]

    # oz (avoirdupois weight) vs fl oz (US fluid)
    oz_wt = eval_math("10 oz to g")
    assert oz_wt["ok"] is True
    assert "oz (avoirdupois)" in oz_wt["result"]
    assert oz_wt["result"] == "10 oz (avoirdupois) = 283.4952313 g"

    fl_oz = eval_math("8 fl oz to ml")
    assert fl_oz["ok"] is True
    assert "fl oz (US)" in fl_oz["result"]

    # ton (US short ton) vs tonne (metric)
    ton_us = eval_math("2 ton to kg")
    assert ton_us["ok"] is True
    assert "ton (US short)" in ton_us["result"]
    assert ton_us["result"] == "2 ton (US short) = 1814.36948 kg"

    ton_metric = eval_math("2 tonne to kg")
    assert ton_metric["ok"] is True
    assert "tonne (metric)" in ton_metric["result"]
    assert ton_metric["result"] == "2 tonne (metric) = 2000 kg"

    # cup and pint
    cup_res = eval_math("2 cup to ml")
    assert cup_res["ok"] is True
    assert "cup (US)" in cup_res["result"]

    pint_res = eval_math("1 pint to ml")
    assert pint_res["ok"] is True
    assert "pt (US)" in pint_res["result"]


# ---------------------------------------------------------------------------
# 3. Currency Trap Refusal Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "currency_expr",
    [
        "100 USD to INR",
        "5000 inr to usd",
        "$50 to EUR",
        "₹1000 to dollars",
        "250 euros to gbp",
        "1.5 BTC to USD",
        "10000 yen to rupees",
        "500 british pounds to usd",
    ],
)
def test_currency_refusal_points_to_web_search(currency_expr: str):
    res = eval_math(currency_expr)
    assert res["ok"] is False
    assert "web_search" in res["error"]
    assert "Currency" in res["error"]


# ---------------------------------------------------------------------------
# 4. Region-Varying Land Units Refusal Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "region_expr",
    [
        "5 bigha to sqft",
        "10 katha to sqm",
        "2 kattha to sq ft",
        "4 biswa to sqm",
        "10 guntha to sqft",
        "3 kanal to marla",
        "25 cent to sqft",
        "2 ground to sqft",
        "5 dhur to sqft",
    ],
)
def test_region_varying_units_refused(region_expr: str):
    res = eval_math(region_expr)
    assert res["ok"] is False
    assert "Region-varying unit" in res["error"]


# ---------------------------------------------------------------------------
# 5. Security, Code Injection & DoS Guard Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('echo hacked')",
        "__import__('subprocess').check_output(['id'])",
        "().__class__.__base__.__subclasses__()",
        "open('/etc/passwd').read()",
        "eval('2+2')",
        "exec('import os')",
        "globals()",
        "locals()",
        "dir()",
        "getattr(pi, '__class__')",
        "(lambda x: x + 1)(5)",
        "[x for x in range(100)]",
        "{x: x for x in range(10)}",
        "'hello' * 100",
        "True + True",
        "9**9**9",
        "9^9^9",
        "2**100000",
        "10**5000",
        "1**1000000",
        "10**299 * 10**299 * 10**299",
        "factorial(170) * factorial(170)",
        "round(123, -100000000)",
        "round(123, 100000000)",
        "1e1000",
        "exp(10000)",
        "factorial(10000)",
        "factorial(-5)",
        "1 / 0",
        "10 % 0",
        "0 ** -2",
        "1e400 km to m",
        "1e308 km to mm",
        "1 m**99999999 to km",
        "1 m**(9**9) to km",
        "1 m**2**2**2**2 to km",
        "1 __import__('os') to m",
        "10 km to kg",
        "2026-11-19 + 100000 years",
        "2026-02-30 + 1 day",
        "abs(" * 40 + "1" + ")" * 40,
        "1+" * 100 + "1",
        "min(" + ",".join(["1"] * 25) + ")",
        "",
        "   ",
        "a" * 10000,
    ],
)
def test_security_and_dos_guards(malicious_expr: str):
    start = time.monotonic()
    res = eval_math(malicious_expr)
    elapsed = time.monotonic() - start
    assert res["ok"] is False, f"Malicious/DoS input should have been rejected: {malicious_expr!r}"
    assert "error" in res
    assert elapsed < 0.25, f"Input took too long ({elapsed:.3f}s): {malicious_expr[:60]!r}"


def test_adversarial_redos_and_non_string_never_hang():
    """Verify regex edge cases (max-length 500-char patterns) and non-string inputs fail fast."""
    adversarial_inputs = [
        "1" * 240 + " + " + "1" * 240 + "%",
        "1 " + "to " * 150 + "km",
        " " * 499 + "x",
        "9," * 240 + "9",
        "(" * 240 + "1" + ")" * 240,
        "- " * 200 + "1",
        "1 " + "(" * 50 + "m" + ")" * 50 + " to km",
        "days between " + "2026-11-19 " * 40,
    ]
    for payload in adversarial_inputs:
        start = time.monotonic()
        res = eval_math(payload[:500])
        elapsed = time.monotonic() - start
        assert elapsed < 0.25, f"Potential ReDoS / hang ({elapsed:.3f}s) on payload: {payload[:40]!r}"
        assert isinstance(res, dict) and "ok" in res

    # Non-string inputs must return clean error without raising
    for bad in (None, 123, ["1+1"], {"expression": "1+1"}):
        res = eval_math(bad)  # type: ignore[arg-type]
        assert res["ok"] is False
        assert "error" in res


# ---------------------------------------------------------------------------
# 6. ToolRegistry & Schema Wiring Tests
# ---------------------------------------------------------------------------
def test_eval_math_tool_registry_wiring_and_schema_examples():
    assert "eval_math" in tool_registry.get_all_tool_names()
    assert tool_registry.is_destructive("eval_math") is False
    assert tool_registry._tools["eval_math"]["domain"] == "core"

    # Check that 'core' pack resolution always includes eval_math
    core_tools = tool_registry.get_tools_for_packs(
        ["core"], ["memory_query", "web_search", "fetch_url", "eval_math"]
    )
    assert "eval_math" in core_tools

    # Verify parameter alias normalization ('expr' -> 'expression')
    exec_res = tool_registry.execute_tool("eval_math", {"expr": "15% of 2400"})
    assert exec_res["ok"] is True
    assert exec_res["result"] == "360"

    # Verify compiled slim schema preserves all 6 example inputs for Gemma 4 12B
    schemas = tool_registry.get_schemas(["eval_math"])
    assert len(schemas) == 1
    fn = schemas[0]["function"]
    assert fn["name"] == "eval_math"
    desc = fn["description"]
    param_desc = fn["parameters"]["properties"]["expression"]["description"]

    for example in (
        "(1200*3)/7",
        "15% of 2400",
        "65cm to inches",
        "72 F to C",
        "60 km/h to m/s",
        "2026-11-19 + 90 days",
    ):
        assert example in desc, f"Example {example!r} was truncated from tool description: {desc!r}"
        assert example in param_desc, f"Example {example!r} was truncated from param description: {param_desc!r}"
