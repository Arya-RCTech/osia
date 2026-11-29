"""
Strict 3-Shape Math, Unit Conversion & Date Arithmetic Evaluator for OSIA.

Design Rules:
1. The tool does NOT parse arbitrary English prose; the LLM translates natural
   language into one of three strict grammar shapes:
   - Shape 1 (Math): '(1200*3)/7', 'sqrt(144)', '15% of 2400', '6.022e23 * 2'
   - Shape 2 (Conversion): '65cm to inches', '5 km to miles', '72 F to C',
     '60 km/h to m/s', '5 crore to lakh'
   - Shape 3 (Dates): 'days between 2026-11-19 and 2027-03-01',
     '2026-11-19 + 90 days'
2. Under the hood:
   - Math: AST whitelist (numbers, basic operators, parentheses, whitelisted
     math functions, and pi/e/tau/lakh/crore). No arbitrary names, attributes,
     subscripts, lambdas, or non-whitelisted calls. Input length and exponent
     magnitude are strictly capped to prevent DoS ('9**9**9').
   - Conversions: pint UnitRegistry (with F -> degF, C -> degC mapping and
     custom Indian units lakh=1e5, crore=1e7).
   - Dates: plain Python datetime / dateutil.relativedelta.
3. Purposeful Traps Handled:
   - Currency: Refuses and directs to web_search (never guesses exchange rates).
   - Ambiguous units (oz, gallon/gal, ton, cup, pint, quart): Disambiguates and
     explicitly echoes the interpreted unit in the output string
     (e.g., '5 gal (US) = 18.92705892 L').
   - Region-varying units (bigha, katha, biswa, guntha, ground, cent, kanal,
     marla, chatak, dhur): Refuses unless an explicit factor is provided.
   - Float noise: Formats numbers to 10 significant digits so '0.1 + 0.2'
     evaluates cleanly to '0.3'.
"""

import ast
import datetime
import math
import re
from typing import Any, Callable, Dict, Optional, Tuple, Union

import pint
from dateutil.relativedelta import relativedelta
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Hard DoS / Safety Limits
# ---------------------------------------------------------------------------
MAX_INPUT_LENGTH = 500
MAX_AST_NODES = 128
MAX_AST_DEPTH = 32
MAX_EXPONENT = 1000
MAX_LOG10_MAGNITUDE = 300.0  # Rejects any a**b where b * log10(|a|) > 300
MAX_INT_BITS = 1024          # Rejects any intermediate integer > 2^1024 (~1.8e308)
MAX_FACTORIAL_ARG = 170      # 171! overflows IEEE-754 64-bit float
MAX_ROUND_NDIGITS = 100      # Prevents round(1, -10**9) CPU/memory hang
MAX_UNIT_EXPR_LENGTH = 64    # Caps pint unit expression length
MAX_UNIT_EXPONENT = 6        # Caps unit exponents in pint (e.g. m**6)

# ---------------------------------------------------------------------------
# Purposeful Trap 1: Currency Tokens & Symbols (Refuse -> point to web_search)
# ---------------------------------------------------------------------------
_CURRENCY_SYMBOLS = ("$", "₹", "€", "£", "¥", "₩", "₽", "₺", "₫", "₱", "₦")

_CURRENCY_CODES = frozenset({
    "usd", "inr", "eur", "gbp", "jpy", "aud", "cad", "chf", "cny", "rmb",
    "hkd", "sgd", "nzd", "krw", "sek", "nok", "dkk", "zar", "brl", "mxn",
    "aed", "sar", "thb", "myr", "idr", "php", "vnd", "pkr", "bdt", "lkr",
    "npr", "btc", "eth", "sol", "xrp", "usdt", "usdc", "doge",
    "dollar", "dollars", "rupee", "rupees", "rs", "euro", "euros",
    "pound", "pounds", "sterling", "yen", "yuan", "franc", "francs",
    "dirham", "dirhams", "riyal", "riyals", "baht", "ringgit", "bitcoin",
})

# Note: "pound" / "pounds" can mean weight (lb) or currency (GBP).
# We treat "pound/pounds" as currency ONLY when paired with another currency or
# "sterling" / "gbp"; otherwise "pounds" in unit conversion means "lb".
_STRICT_CURRENCY_CODES = _CURRENCY_CODES - {"pound", "pounds"}

# ---------------------------------------------------------------------------
# Purposeful Trap 2: Region-Varying Land Units (Refuse)
# ---------------------------------------------------------------------------
_REGION_VARYING_UNITS = frozenset({
    "bigha", "bighas",
    "katha", "kathas", "kattha", "katthas", "cottah", "cottahs",
    "biswa", "biswas",
    "guntha", "gunthas", "gunta", "guntas",
    "ground", "grounds",
    "cent", "cents",
    "kanal", "kanals",
    "marla", "marlas",
    "chatak", "chataks", "chhatak",
    "dhur", "dhurs",
    "ankanam", "ankanams",
    "kuncham", "lecha",
})

# ---------------------------------------------------------------------------
# Purposeful Trap 3: Ambiguous Units (Echo Explicit Interpretation)
# ---------------------------------------------------------------------------
# Maps canonical lowercase unit token -> (pint_unit_expr, echoed_display_label)
_AMBIGUOUS_UNIT_MAP: Dict[str, Tuple[str, str]] = {
    "oz": ("oz", "oz (avoirdupois)"),
    "ounce": ("oz", "oz (avoirdupois)"),
    "ounces": ("oz", "oz (avoirdupois)"),
    "fl oz": ("fluid_ounce", "fl oz (US)"),
    "fl_oz": ("fluid_ounce", "fl oz (US)"),
    "floz": ("fluid_ounce", "fl oz (US)"),
    "fluid ounce": ("fluid_ounce", "fl oz (US)"),
    "fluid ounces": ("fluid_ounce", "fl oz (US)"),
    "gal": ("gallon", "gal (US)"),
    "gallon": ("gallon", "gal (US)"),
    "gallons": ("gallon", "gal (US)"),
    "us gal": ("gallon", "gal (US)"),
    "us gallon": ("gallon", "gal (US)"),
    "us gallons": ("gallon", "gal (US)"),
    "imp gal": ("imperial_gallon", "gal (Imperial)"),
    "imperial gal": ("imperial_gallon", "gal (Imperial)"),
    "imperial gallon": ("imperial_gallon", "gal (Imperial)"),
    "imperial gallons": ("imperial_gallon", "gal (Imperial)"),
    "uk gal": ("imperial_gallon", "gal (Imperial)"),
    "uk gallon": ("imperial_gallon", "gal (Imperial)"),
    "uk gallons": ("imperial_gallon", "gal (Imperial)"),
    "ton": ("ton", "ton (US short)"),
    "tons": ("ton", "ton (US short)"),
    "short ton": ("ton", "ton (US short)"),
    "short tons": ("ton", "ton (US short)"),
    "us ton": ("ton", "ton (US short)"),
    "us tons": ("ton", "ton (US short)"),
    "tonne": ("metric_ton", "tonne (metric)"),
    "tonnes": ("metric_ton", "tonne (metric)"),
    "metric ton": ("metric_ton", "tonne (metric)"),
    "metric tons": ("metric_ton", "tonne (metric)"),
    "cup": ("cup", "cup (US)"),
    "cups": ("cup", "cup (US)"),
    "pt": ("pint", "pt (US)"),
    "pint": ("pint", "pt (US)"),
    "pints": ("pint", "pt (US)"),
    "imp pint": ("imperial_pint", "pt (Imperial)"),
    "imperial pint": ("imperial_pint", "pt (Imperial)"),
    "imperial pints": ("imperial_pint", "pt (Imperial)"),
    "uk pint": ("imperial_pint", "pt (Imperial)"),
    "qt": ("quart", "qt (US)"),
    "quart": ("quart", "qt (US)"),
    "quarts": ("quart", "qt (US)"),
}

# ---------------------------------------------------------------------------
# Pint UnitRegistry Initialization (Singleton)
# ---------------------------------------------------------------------------
_UREG: Optional[pint.UnitRegistry] = None


def _get_ureg() -> pint.UnitRegistry:
    global _UREG
    if _UREG is None:
        ureg = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
        # Define custom Indian & magnitude number units so conversions like
        # '5 crore to lakh' or '2.5 lakh to thousand' work seamlessly in pint.
        ureg.define("thousand = 1e3 = k")
        ureg.define("lakh = 1e5 = lakhs = lac = lacs")
        ureg.define("million = 1e6 = millions")
        ureg.define("crore = 1e7 = crores = cr")
        ureg.define("billion = 1e9 = billions")
        ureg.define("trillion = 1e12 = trillions")
        _UREG = ureg
    return _UREG


# ---------------------------------------------------------------------------
# Float Noise Formatting (~10 Significant Digits)
# ---------------------------------------------------------------------------
def _format_number(val: Union[int, float]) -> str:
    """
    Format a numeric value to ~10 significant digits, stripping float noise
    so that 0.1 + 0.2 -> '0.3' and exact integers render without '.0'.
    """
    if isinstance(val, bool):
        raise ValueError("Boolean values are not valid numbers.")
    if isinstance(val, int):
        return str(val)
    if math.isnan(val) or math.isinf(val):
        raise ValueError("Result is not a finite number (overflow or NaN).")

    # Snap near-zero floating residuals (e.g. cos(pi/2) == 6.12e-17) only when
    # wait: don't snap deliberate scientific numbers like 1e-20! Only snap via 10g.
    if val == 0.0:
        return "0"

    # If within standard decimal display range, round to 10 significant digits
    formatted = f"{val:.10g}"
    # Normalize "-0" to "0"
    if formatted in ("-0", "-0.0"):
        return "0"
    return formatted


def _to_clean_numeric(val: Union[int, float]) -> Union[int, float]:
    """Return int if the value is an exact integer (within 10 sig figs), else float rounded to 10 sig figs."""
    s = _format_number(val)
    if "e" not in s and "E" not in s and "." not in s:
        try:
            return int(s)
        except ValueError:
            pass
    return float(s)


# ---------------------------------------------------------------------------
# AST Whitelist Math Evaluator (Shape 1)
# ---------------------------------------------------------------------------
def _safe_factorial(x: Union[int, float]) -> int:
    if isinstance(x, float):
        if not x.is_integer():
            raise ValueError("factorial() requires an integer argument.")
        x = int(x)
    if not isinstance(x, int) or isinstance(x, bool):
        raise ValueError("factorial() requires an integer argument.")
    if x < 0:
        raise ValueError("factorial() not defined for negative values.")
    if x > MAX_FACTORIAL_ARG:
        raise ValueError(f"factorial() argument too large (max {MAX_FACTORIAL_ARG}).")
    return math.factorial(x)


def _safe_gcd(a: Union[int, float], b: Union[int, float]) -> int:
    if isinstance(a, float) and a.is_integer():
        a = int(a)
    if isinstance(b, float) and b.is_integer():
        b = int(b)
    if not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("gcd() requires integer arguments.")
    return math.gcd(a, b)


def _safe_lcm(a: Union[int, float], b: Union[int, float]) -> int:
    if isinstance(a, float) and a.is_integer():
        a = int(a)
    if isinstance(b, float) and b.is_integer():
        b = int(b)
    if not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("lcm() requires integer arguments.")
    return math.lcm(a, b)


def _safe_cbrt(x: Union[int, float]) -> float:
    if hasattr(math, "cbrt"):
        return math.cbrt(x)
    return math.copysign(abs(x) ** (1.0 / 3.0), x)


def _safe_log(x: Union[int, float], base: Optional[Union[int, float]] = None) -> float:
    if base is None:
        return math.log(x)
    return math.log(x, base)


def _safe_round(x: Union[int, float], ndigits: Optional[Union[int, float]] = None) -> Union[int, float]:
    if ndigits is None:
        return round(x)
    if isinstance(ndigits, float):
        if not ndigits.is_integer():
            raise ValueError("round() ndigits must be an integer.")
        ndigits = int(ndigits)
    if not isinstance(ndigits, int) or isinstance(ndigits, bool):
        raise ValueError("round() ndigits must be an integer.")
    if abs(ndigits) > MAX_ROUND_NDIGITS:
        raise ValueError(
            f"round() ndigits ({ndigits}) exceeds maximum allowed range (±{MAX_ROUND_NDIGITS})."
        )
    return round(x, ndigits)


_ALLOWED_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "cbrt": _safe_cbrt,
    "abs": abs,
    "round": _safe_round,
    "floor": math.floor,
    "ceil": math.ceil,
    "min": min,
    "max": max,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "degrees": math.degrees,
    "radians": math.radians,
    "log": _safe_log,
    "ln": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "factorial": _safe_factorial,
    "gcd": _safe_gcd,
    "lcm": _safe_lcm,
    "hypot": math.hypot,
}

_ALLOWED_CONSTANTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "lacs": 1e5,
    "crore": 1e7,
    "crores": 1e7,
    "million": 1e6,
    "billion": 1e9,
    "trillion": 1e12,
}


def _check_magnitude(val: Union[int, float]) -> Union[int, float]:
    """Enforce finite float and bounded integer bit-length on every intermediate AST result."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Unsupported value type: {type(val).__name__}")
    if isinstance(val, int):
        if val.bit_length() > MAX_INT_BITS:
            raise ValueError(
                f"Integer result exceeds maximum allowed magnitude (2^{MAX_INT_BITS})."
            )
        return val
    if math.isnan(val) or math.isinf(val):
        raise ValueError("Numeric overflow or NaN encountered.")
    return val


def _safe_pow(base: Union[int, float], exp: Union[int, float]) -> Union[int, float]:
    """Evaluate base ** exp with strict overflow and CPU hang guards."""
    _check_magnitude(base)
    _check_magnitude(exp)
    if abs(exp) > MAX_EXPONENT:
        raise ValueError(
            f"Exponent {exp} exceeds maximum allowed limit ({MAX_EXPONENT})."
        )
    if base == 0 and exp < 0:
        raise ZeroDivisionError("0 cannot be raised to a negative power.")
    if base < 0 and isinstance(exp, float) and not exp.is_integer():
        raise ValueError("Negative base raised to a fractional power yields a complex number.")

    if abs(base) > 1.0 and exp > 0:
        est_log10 = float(exp) * math.log10(abs(float(base)))
        if est_log10 > MAX_LOG10_MAGNITUDE:
            raise ValueError(
                f"Power expression overflows maximum magnitude (10^{int(MAX_LOG10_MAGNITUDE)})."
            )
    elif 0.0 < abs(base) < 1.0 and exp < 0:
        est_log10 = float(exp) * math.log10(abs(float(base)))
        if est_log10 > MAX_LOG10_MAGNITUDE:
            raise ValueError(
                f"Power expression overflows maximum magnitude (10^{int(MAX_LOG10_MAGNITUDE)})."
            )

    result = base ** exp
    if isinstance(result, complex):
        raise ValueError("Complex number results are not supported.")
    return _check_magnitude(result)


def _eval_ast_node(node: ast.AST, depth: int = 0) -> Union[int, float]:
    """Recursively evaluate a whitelisted AST node with strict depth and magnitude guards."""
    if depth > MAX_AST_DEPTH:
        raise ValueError(f"Expression nesting too deep (max {MAX_AST_DEPTH} levels).")

    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, depth + 1)

    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Unsupported literal type: {type(val).__name__}")
        return _check_magnitude(val)

    if isinstance(node, ast.Name):
        name_lower = node.id.lower()
        if name_lower in _ALLOWED_CONSTANTS:
            return _ALLOWED_CONSTANTS[name_lower]
        raise ValueError(
            f"Unknown identifier '{node.id}'. Only math constants (pi, e, tau, lakh, crore) are allowed."
        )

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, depth + 1)
        if isinstance(node.op, ast.UAdd):
            return _check_magnitude(+operand)
        if isinstance(node.op, ast.USub):
            return _check_magnitude(-operand)
        raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, depth + 1)
        right = _eval_ast_node(node.right, depth + 1)
        op = node.op

        if isinstance(op, ast.Add):
            return _check_magnitude(left + right)
        if isinstance(op, ast.Sub):
            return _check_magnitude(left - right)
        if isinstance(op, ast.Mult):
            return _check_magnitude(left * right)
        if isinstance(op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero.")
            return _check_magnitude(left / right)
        if isinstance(op, ast.FloorDiv):
            if right == 0:
                raise ZeroDivisionError("Division by zero.")
            return _check_magnitude(left // right)
        if isinstance(op, ast.Mod):
            if right == 0:
                raise ZeroDivisionError("Modulo by zero.")
            return _check_magnitude(left % right)
        if isinstance(op, ast.Pow):
            return _safe_pow(left, right)

        raise ValueError(f"Unsupported binary operator: {type(op).__name__}")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Attribute or indirect function calls are forbidden.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in math functions.")
        func_name = node.func.id.lower()
        if func_name not in _ALLOWED_FUNCTIONS:
            raise ValueError(
                f"Unsupported function '{node.func.id}'. Allowed: {', '.join(sorted(_ALLOWED_FUNCTIONS))}."
            )
        if len(node.args) > 16:
            raise ValueError(f"Too many arguments to '{func_name}' (max 16).")
        args = [_eval_ast_node(arg, depth + 1) for arg in node.args]
        if not args:
            raise ValueError(f"Function '{func_name}' requires at least 1 argument.")
        return _check_magnitude(_ALLOWED_FUNCTIONS[func_name](*args))

    raise ValueError(f"Disallowed syntax element: {type(node).__name__}")


_MULTIPLIER_WORDS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(lakh|lakhs|lac|lacs|crore|crores|cr|thousand|million|millions|billion|billions|trillion|trillions)\b",
    re.IGNORECASE,
)

_MULTIPLIER_VALUES: Dict[str, float] = {
    "thousand": 1e3,
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "lacs": 1e5,
    "million": 1e6,
    "millions": 1e6,
    "crore": 1e7,
    "crores": 1e7,
    "cr": 1e7,
    "billion": 1e9,
    "billions": 1e9,
    "trillion": 1e12,
    "trillions": 1e12,
}

# Matches '15% of 2400' or '12.5% of (1200 + 400)'
_PCT_OF_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*%\s+of\s+(.+)$",
    re.IGNORECASE,
)

# Matches '200 + 15%' or '500 - 20%'
_PCT_ADD_SUB_RE = re.compile(
    r"^\s*(.+?)\s*([+-])\s*(\d+(?:\.\d+)?)\s*%\s*$",
)

# Matches standalone 'N%' tokens followed by non-identifier/non-number (i.e. not modulo like '10 % 3')
# Specifically: '50% * 200' -> '(50/100) * 200' or bare '15%' -> '(15/100)'
_STANDALONE_PCT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d\w(])"
)


def _normalize_math_expr(expr: str) -> str:
    """
    Perform bounded syntax normalization for Shape 1 math expressions:
    - Strip digit grouping commas between digits (e.g. '1,200,000' -> '1200000',
      preserving function argument commas like 'min(1, 2)' or 'round(3.14159, 2)').
    - Normalize '^' -> '**', '×' -> '*', '÷' -> '/', '−' -> '-'.
    - Expand '<num> lakh/crore/million/billion' -> '(<num> * <factor>)'.
    - Expand 'A% of B' -> '((A / 100) * (B))' and 'A +/- B%' -> '((A) * (1 +/- (B)/100))'.
    """
    s = expr.strip()

    # Strip thousand-separator commas ONLY when immediately followed by 3 digits
    # and not inside a function call's comma-separated args (e.g. '1,200' -> '1200').
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\b|,\d{3}))", "", s)

    # Unicode operator normalization
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    s = s.replace("^", "**")

    # Symbol constants
    s = s.replace("π", "pi")

    # Expand '<num> lakh/crore/...'
    def _replace_mult(m: re.Match) -> str:
        num_str = m.group(1)
        word = m.group(2).lower()
        factor = _MULTIPLIER_VALUES[word]
        return f"({num_str} * {factor})"

    s = _MULTIPLIER_WORDS_RE.sub(_replace_mult, s)

    # Percentage shape 1: '15% of 2400'
    m_pct_of = _PCT_OF_RE.match(s)
    if m_pct_of:
        pct_val = m_pct_of.group(1)
        rest = m_pct_of.group(2)
        return f"(({pct_val} / 100.0) * ({rest}))"

    # Percentage shape 2: '200 + 15%' or '200 - 15%'
    m_pct_add = _PCT_ADD_SUB_RE.match(s)
    if m_pct_add:
        base_expr = m_pct_add.group(1)
        op = m_pct_add.group(2)
        pct_val = m_pct_add.group(3)
        return f"(({base_expr}) * (1.0 {op} ({pct_val} / 100.0)))"

    # Percentage shape 3: standalone '50%' or '50% * 80'
    s = _STANDALONE_PCT_RE.sub(r"(\1 / 100.0)", s)

    return s


def _eval_math_shape(expr: str) -> Dict[str, Any]:
    """Evaluate Shape 1 (pure math expression) using the strict AST whitelist."""
    norm = _normalize_math_expr(expr)
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError as exc:
        raise ValueError(
            f"Invalid syntax in '{expr}'. Expected a math expression (e.g. '(1200*3)/7', '15% of 2400'), "
            f"unit conversion (e.g. '65cm to inches'), or date expression (e.g. '2026-11-19 + 90 days')."
        ) from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise ValueError(f"Expression is too complex ({node_count} AST nodes, max {MAX_AST_NODES}).")

    raw_val = _eval_ast_node(tree)
    formatted = _format_number(raw_val)
    clean_num = _to_clean_numeric(raw_val)
    return {
        "ok": True,
        "type": "math",
        "expression": expr,
        "result": formatted,
        "value": clean_num,
    }


# ---------------------------------------------------------------------------
# Date Arithmetic & Date Diffs Evaluator (Shape 3)
# ---------------------------------------------------------------------------
_DATE_TOKEN_PATTERN = r"(?:\d{4}-\d{2}-\d{2}|today|tomorrow|yesterday)"

_DAYS_BETWEEN_RE = re.compile(
    rf"^\s*(?:(days?|weeks?|months?|hours?)\s+between|difference\s+between|diff\s+between)?\s*"
    rf"({_DATE_TOKEN_PATTERN})\s+(?:and|to|until|-|–)\s+({_DATE_TOKEN_PATTERN})\s*$",
    re.IGNORECASE,
)

_DATE_OFFSET_RE = re.compile(
    rf"^\s*({_DATE_TOKEN_PATTERN})\s*([+-])\s*(\d+)\s*(days?|d|weeks?|w|months?|mo|years?|yr|yrs|y)\s*$",
    re.IGNORECASE,
)


def _parse_date_token(token: str) -> datetime.date:
    t = token.strip().lower()
    today = datetime.date.today()
    if t == "today":
        return today
    if t == "tomorrow":
        return today + datetime.timedelta(days=1)
    if t == "yesterday":
        return today - datetime.timedelta(days=1)
    try:
        return datetime.date.fromisoformat(t)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date '{token}'. Expected YYYY-MM-DD.") from exc


def _try_eval_date_shape(expr: str) -> Optional[Dict[str, Any]]:
    """
    Attempt to match and evaluate Shape 3 (Date differences or Date +/- offset).
    Returns None if the expression is not a date expression.
    """
    s = expr.strip()

    # Check if 'between' or ISO dates are present so we don't accidentally match subtraction
    # NOTE: '2026-11-19 - 2027-03-01' has full YYYY-MM-DD tokens on both sides.
    m_between = _DAYS_BETWEEN_RE.match(s)
    if m_between:
        unit = (m_between.group(1) or "days").lower()
        d1 = _parse_date_token(m_between.group(2))
        d2 = _parse_date_token(m_between.group(3))
        delta_days = (d2 - d1).days
        abs_days = abs(delta_days)

        if unit.startswith("week"):
            weeks = delta_days / 7.0
            weeks_fmt = _format_number(weeks)
            return {
                "ok": True,
                "type": "date",
                "expression": expr,
                "result": f"{weeks_fmt} weeks ({delta_days} days)",
                "days": delta_days,
                "abs_days": abs_days,
                "weeks": _to_clean_numeric(weeks),
            }
        if unit.startswith("hour"):
            hours = delta_days * 24
            return {
                "ok": True,
                "type": "date",
                "expression": expr,
                "result": f"{hours} hours ({delta_days} days)",
                "days": delta_days,
                "abs_days": abs_days,
                "hours": hours,
            }
        if unit.startswith("month"):
            rd = relativedelta(d2, d1)
            total_months = rd.years * 12 + rd.months
            return {
                "ok": True,
                "type": "date",
                "expression": expr,
                "result": f"{total_months} months, {rd.days} days ({delta_days} days total)",
                "days": delta_days,
                "abs_days": abs_days,
            }

        day_word = "day" if abs_days == 1 else "days"
        return {
            "ok": True,
            "type": "date",
            "expression": expr,
            "result": f"{delta_days} {day_word}",
            "days": delta_days,
            "abs_days": abs_days,
        }

    m_offset = _DATE_OFFSET_RE.match(s)
    if m_offset:
        base_date = _parse_date_token(m_offset.group(1))
        sign = 1 if m_offset.group(2) == "+" else -1
        amount = int(m_offset.group(3))
        if amount > 100000:
            raise ValueError("Date offset exceeds maximum supported range (100,000).")
        unit = m_offset.group(4).lower()

        if unit in ("day", "days", "d"):
            target = base_date + datetime.timedelta(days=sign * amount)
        elif unit in ("week", "weeks", "w"):
            target = base_date + datetime.timedelta(weeks=sign * amount)
        elif unit in ("month", "months", "mo"):
            target = base_date + relativedelta(months=sign * amount)
        elif unit in ("year", "years", "yr", "yrs", "y"):
            target = base_date + relativedelta(years=sign * amount)
        else:
            raise ValueError(f"Unsupported date offset unit '{unit}'.")

        iso_str = target.isoformat()
        weekday = target.strftime("%A")
        return {
            "ok": True,
            "type": "date",
            "expression": expr,
            "result": f"{iso_str} ({weekday})",
            "date": iso_str,
            "weekday": weekday,
        }

    # Catch malformed 'days between ...' so we give a clear date error instead of AST syntax error
    if re.match(r"^\s*(?:days?|weeks?|months?|hours?|difference)\s+between\b", s, re.IGNORECASE):
        raise ValueError(
            f"Invalid date format in '{expr}'. Expected ISO dates (YYYY-MM-DD), e.g. "
            "'days between 2026-11-19 and 2027-03-01'."
        )

    return None


# ---------------------------------------------------------------------------
# Unit Conversion Evaluator (Shape 2 — via pint)
# ---------------------------------------------------------------------------
# Matches '<number_or_expr><optional_space><from_unit> to|in|into|as|-> <to_unit>'
# Examples:
#   '65cm to inches'
#   '5 km to miles'
#   '72 F to C'
#   '-40 °C to °F'
#   '60 km/h to m/s'
#   '5 crore to lakh'
#   '500000 to lakh'
#   '1/2 cup to ml'
_CONVERSION_SPLIT_RE = re.compile(
    r"^\s*(.+?)\s+(?:to|in|into|as|->|=>)\s+([a-zA-Z°µμ/\^\*\-\d\s]+?)\s*$",
    re.IGNORECASE,
)

# Splitting the left side '<magnitude> <from_unit>' (including glued '65cm', '-40F', '1/2 cup', '6.02e23 J')
_QTY_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d+\s*/\s*\d+|\d+(?:\.\d+)?(?:e[+-]?\d+)?))\s*(.*)$",
    re.IGNORECASE,
)

# Temperature & Shorthand Unit Alias Table
# Crucial: pint reads 'F' as farad and 'C' as coulomb!
_UNIT_SHORTHAND_MAP: Dict[str, Tuple[str, str]] = {
    # Temperature
    "f": ("degF", "°F"),
    "°f": ("degF", "°F"),
    "degf": ("degF", "°F"),
    "degree f": ("degF", "°F"),
    "degrees f": ("degF", "°F"),
    "fahrenheit": ("degF", "°F"),
    "degree fahrenheit": ("degF", "°F"),
    "degrees fahrenheit": ("degF", "°F"),
    "c": ("degC", "°C"),
    "°c": ("degC", "°C"),
    "degc": ("degC", "°C"),
    "degree c": ("degC", "°C"),
    "degrees c": ("degC", "°C"),
    "celsius": ("degC", "°C"),
    "centigrade": ("degC", "°C"),
    "degree celsius": ("degC", "°C"),
    "degrees celsius": ("degC", "°C"),
    "k": ("kelvin", "K"),
    "°k": ("kelvin", "K"),
    "degk": ("kelvin", "K"),
    "kelvin": ("kelvin", "K"),
    "kelvins": ("kelvin", "K"),
    # Area shorthands
    "sqm": ("m**2", "m²"),
    "sq m": ("m**2", "m²"),
    "sq meter": ("m**2", "m²"),
    "sq meters": ("m**2", "m²"),
    "square meter": ("m**2", "m²"),
    "square meters": ("m**2", "m²"),
    "square metre": ("m**2", "m²"),
    "square metres": ("m**2", "m²"),
    "sqft": ("ft**2", "ft²"),
    "sq ft": ("ft**2", "ft²"),
    "sq foot": ("ft**2", "ft²"),
    "sq feet": ("ft**2", "ft²"),
    "square foot": ("ft**2", "ft²"),
    "square feet": ("ft**2", "ft²"),
    "sqkm": ("km**2", "km²"),
    "sq km": ("km**2", "km²"),
    "square kilometer": ("km**2", "km²"),
    "square kilometers": ("km**2", "km²"),
    "sqmi": ("mi**2", "mi²"),
    "sq mi": ("mi**2", "mi²"),
    "square mile": ("mi**2", "mi²"),
    "square miles": ("mi**2", "mi²"),
    "sqin": ("inch**2", "in²"),
    "sq in": ("inch**2", "in²"),
    "square inch": ("inch**2", "in²"),
    "square inches": ("inch**2", "in²"),
    "sqyd": ("yd**2", "yd²"),
    "sq yd": ("yd**2", "yd²"),
    "square yard": ("yd**2", "yd²"),
    "square yards": ("yd**2", "yd²"),
    # Volume shorthands
    "cbm": ("m**3", "m³"),
    "cu m": ("m**3", "m³"),
    "cubic meter": ("m**3", "m³"),
    "cubic meters": ("m**3", "m³"),
    "cuft": ("ft**3", "ft³"),
    "cu ft": ("ft**3", "ft³"),
    "cubic foot": ("ft**3", "ft³"),
    "cubic feet": ("ft**3", "ft³"),
    "cc": ("cm**3", "cm³"),
    "l": ("liter", "L"),
    "liter": ("liter", "L"),
    "liters": ("liter", "L"),
    "litre": ("liter", "L"),
    "litres": ("liter", "L"),
    "ml": ("milliliter", "mL"),
    "milliliter": ("milliliter", "mL"),
    "milliliters": ("milliliter", "mL"),
    "millilitre": ("milliliter", "mL"),
    "millilitres": ("milliliter", "mL"),
    # Speed shorthands
    "kmph": ("km / hour", "km/h"),
    "kph": ("km / hour", "km/h"),
    "km/h": ("km / hour", "km/h"),
    "km/hr": ("km / hour", "km/h"),
    "mph": ("mile / hour", "mph"),
    "mi/h": ("mile / hour", "mph"),
    "mi/hr": ("mile / hour", "mph"),
    "mps": ("m / second", "m/s"),
    "m/s": ("m / second", "m/s"),
    "m/sec": ("m / second", "m/s"),
    "fps": ("ft / second", "ft/s"),
    "ft/s": ("ft / second", "ft/s"),
    # Common length/mass aliases
    "in": ("inch", "in"),
    "inch": ("inch", "in"),
    "inches": ("inch", "in"),
    "\"": ("inch", "in"),
    "ft": ("foot", "ft"),
    "foot": ("foot", "ft"),
    "feet": ("foot", "ft"),
    "yd": ("yard", "yd"),
    "yard": ("yard", "yd"),
    "yards": ("yard", "yd"),
    "mi": ("mile", "mi"),
    "mile": ("mile", "mi"),
    "miles": ("mile", "mi"),
    "nmi": ("nautical_mile", "nmi"),
    "nautical mile": ("nautical_mile", "nmi"),
    "nautical miles": ("nautical_mile", "nmi"),
    "lb": ("pound", "lb"),
    "lbs": ("pound", "lb"),
    "pound": ("pound", "lb"),
    "pounds": ("pound", "lb"),
    "kg": ("kilogram", "kg"),
    "kgs": ("kilogram", "kg"),
    "g": ("gram", "g"),
    "gm": ("gram", "g"),
    "gms": ("gram", "g"),
    "gram": ("gram", "g"),
    "grams": ("gram", "g"),
    "mg": ("milligram", "mg"),
    "mcg": ("microgram", "µg"),
    "ug": ("microgram", "µg"),
    # Indian & magnitude units
    "lakh": ("lakh", "lakh"),
    "lakhs": ("lakh", "lakh"),
    "lac": ("lakh", "lakh"),
    "lacs": ("lakh", "lakh"),
    "crore": ("crore", "crore"),
    "crores": ("crore", "crore"),
    "cr": ("crore", "crore"),
    "thousand": ("thousand", "thousand"),
    "million": ("million", "million"),
    "millions": ("million", "million"),
    "billion": ("billion", "billion"),
    "billions": ("billion", "billion"),
    "trillion": ("trillion", "trillion"),
    "trillions": ("trillion", "trillion"),
}


def _resolve_unit(raw_unit: str) -> Tuple[str, str]:
    """
    Resolve a raw unit string into (pint_unit_expression, display_label).
    1. Checks _AMBIGUOUS_UNIT_MAP first so ambiguous units always carry their
       explicit disambiguation label (e.g. 'gal (US)', 'oz (avoirdupois)').
    2. Checks _UNIT_SHORTHAND_MAP next (e.g. 'F' -> ('degF', '°F'), 'C' -> ('degC', '°C')).
    3. Preserves case-sensitive data/metric distinctions ('MB' vs 'Mb') before falling back.
    """
    cleaned = " ".join(raw_unit.strip().split())
    if not cleaned:
        return ("dimensionless", "")

    low = cleaned.lower()

    # 1. Ambiguous units (explicit echo required)
    if low in _AMBIGUOUS_UNIT_MAP:
        return _AMBIGUOUS_UNIT_MAP[low]

    # 2. Case-sensitive data/pressure/power tokens before lowercasing
    # ('MB' = megabyte, 'Mb' = megabit, 'GB' = gigabyte, 'Gb' = gigabit, 'KB' = kilobyte)
    if cleaned in ("B", "KB", "MB", "GB", "TB", "PB", "KiB", "MiB", "GiB", "TiB"):
        return (cleaned, cleaned)
    if cleaned in ("Kb", "Mb", "Gb", "Tb"):
        bit_map = {"Kb": "kilobit", "Mb": "megabit", "Gb": "gigabit", "Tb": "terabit"}
        return (bit_map[cleaned], cleaned)

    # 3. Temperature & common shorthands
    if low in _UNIT_SHORTHAND_MAP:
        return _UNIT_SHORTHAND_MAP[low]

    # 4. Handle superscripts ² and ³
    norm = cleaned.replace("²", "**2").replace("³", "**3").replace("^", "**")
    return (norm, cleaned)


_SAFE_UNIT_EXPR_RE = re.compile(r"^[a-zA-Z0-9_\s/*()\-°µμ]+$")
_UNIT_EXPONENT_RE = re.compile(r"\*\*\s*([+-]?\d+)")


def _validate_pint_unit_expr(unit_expr: str) -> None:
    """
    Strictly bound unit strings before handing them to pint.Unit() to prevent
    pint parser DoS (e.g. 'm**99999999', chained exponents, or deep parens).
    """
    if len(unit_expr) > MAX_UNIT_EXPR_LENGTH:
        raise ValueError(
            f"Unit expression '{unit_expr[:32]}...' exceeds max length ({MAX_UNIT_EXPR_LENGTH})."
        )
    if "__" in unit_expr:
        raise ValueError("Invalid unit expression.")
    if not _SAFE_UNIT_EXPR_RE.match(unit_expr):
        raise ValueError(f"Disallowed characters in unit expression '{unit_expr}'.")
    # Reject chained exponents like 'm**2**3' or parenthesized exponents like 'm**(99)'
    if re.search(r"\*\*\s*\(", unit_expr) or re.search(r"\*\*\s*[+-]?\d+\s*\*\*", unit_expr):
        raise ValueError(f"Nested or parenthesized exponents are not allowed in unit '{unit_expr}'.")
    # Cap paren nesting depth to 2
    depth = 0
    for ch in unit_expr:
        if ch == "(":
            depth += 1
            if depth > 2:
                raise ValueError(f"Unit expression nesting too deep in '{unit_expr}'.")
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Unbalanced parentheses in unit '{unit_expr}'.")
    if depth != 0:
        raise ValueError(f"Unbalanced parentheses in unit '{unit_expr}'.")
    # Cap exponent values in pint expressions (e.g. allow m**2, s**-2, reject m**999999)
    for m in _UNIT_EXPONENT_RE.finditer(unit_expr):
        exp_val = int(m.group(1))
        if abs(exp_val) > MAX_UNIT_EXPONENT:
            raise ValueError(
                f"Unit exponent {exp_val} exceeds maximum allowed limit (±{MAX_UNIT_EXPONENT})."
            )


def _try_eval_conversion_shape(expr: str) -> Optional[Dict[str, Any]]:
    """
    Attempt to match and evaluate Shape 2 ('<val> <from_unit> to <to_unit>').
    Returns None if the expression does not match the conversion grammar.
    """
    m = _CONVERSION_SPLIT_RE.match(expr)
    if not m:
        return None

    lhs = m.group(1).strip()
    rhs_raw = m.group(2).strip()

    # Guard against matching date ranges like '2026-11-19 to 2027-03-01'
    if re.match(r"^\d{4}-\d{2}-\d{2}$", lhs) or re.match(r"^\d{4}-\d{2}-\d{2}$", rhs_raw):
        return None

    m_qty = _QTY_UNIT_RE.match(lhs)
    if m_qty:
        mag_str = m_qty.group(1).strip()
        src_unit_raw = m_qty.group(2).strip()
        if "/" in mag_str:
            num_s, den_s = mag_str.split("/", 1)
            den_v = float(den_s.strip())
            if den_v == 0:
                raise ZeroDivisionError("Division by zero in fraction.")
            magnitude = float(num_s.strip()) / den_v
        else:
            magnitude = float(mag_str)
    else:
        # Handle bare unit conversions like 'km to miles' or 'crore to lakh' -> default magnitude 1
        magnitude = 1.0
        src_unit_raw = lhs

    _check_magnitude(magnitude)

    src_pint_str, src_label = _resolve_unit(src_unit_raw)
    dst_pint_str, dst_label = _resolve_unit(rhs_raw)

    _validate_pint_unit_expr(src_pint_str)
    _validate_pint_unit_expr(dst_pint_str)

    ureg = _get_ureg()
    try:
        src_unit = ureg.Unit(src_pint_str)
    except Exception as exc:
        raise ValueError(f"Unrecognized source unit '{src_unit_raw}'.") from exc

    try:
        dst_unit = ureg.Unit(dst_pint_str)
    except Exception as exc:
        raise ValueError(f"Unrecognized target unit '{rhs_raw}'.") from exc

    try:
        qty = ureg.Quantity(magnitude, src_unit)
        converted = qty.to(dst_unit)
    except pint.DimensionalityError as exc:
        raise ValueError(
            f"Incompatible units: cannot convert '{src_label or src_unit_raw}' to '{dst_label or rhs_raw}' "
            f"({exc})."
        ) from exc

    out_mag = float(converted.magnitude)
    src_mag_fmt = _format_number(_to_clean_numeric(magnitude))
    out_mag_fmt = _format_number(out_mag)
    clean_out_num = _to_clean_numeric(out_mag)

    lhs_display = f"{src_mag_fmt} {src_label}".strip() if src_label else src_mag_fmt
    rhs_display = f"{out_mag_fmt} {dst_label}".strip() if dst_label else out_mag_fmt

    return {
        "ok": True,
        "type": "conversion",
        "expression": expr,
        "result": f"{lhs_display} = {rhs_display}",
        "value": clean_out_num,
        "from_value": _to_clean_numeric(magnitude),
        "from_unit": src_label or "dimensionless",
        "to_unit": dst_label or str(dst_unit),
    }


# ---------------------------------------------------------------------------
# Pre-Flight Trap Detectors (Currency & Region-Varying Units)
# ---------------------------------------------------------------------------
def _check_currency_trap(expr: str) -> Optional[str]:
    """Return an error message if the expression asks for currency conversion/rates."""
    for sym in _CURRENCY_SYMBOLS:
        if sym in expr:
            return (
                f"Currency symbol '{sym}' detected. Currency exchange rates fluctuate live; "
                "please use web_search to look up current exchange rates."
            )

    tokens = [t.lower() for t in re.findall(r"[a-zA-Z]+", expr)]
    token_set = set(tokens)

    # Check strict currency tokens
    matched = token_set & _STRICT_CURRENCY_CODES
    if matched:
        sample = sorted(matched)[0].upper()
        return (
            f"Currency '{sample}' detected. Currency exchange rates fluctuate live; "
            "please use web_search to look up current exchange rates."
        )

    # Check 'pound/pounds' when combined with 'sterling' or 'british' or 'uk'
    if ("pound" in token_set or "pounds" in token_set) and (
        token_set & {"sterling", "british", "uk"}
    ):
        return (
            "Currency 'GBP (British Pound)' detected. Currency exchange rates fluctuate live; "
            "please use web_search to look up current exchange rates."
        )

    return None


def _check_region_unit_trap(expr: str) -> Optional[str]:
    """Return an error message if the expression contains a region-varying land unit."""
    tokens = [t.lower() for t in re.findall(r"[a-zA-Z]+", expr)]
    for tok in tokens:
        if tok in _REGION_VARYING_UNITS:
            return (
                f"Region-varying unit '{tok}' has no single standardized value across states/regions "
                "(e.g., 1 bigha or katha varies significantly by state). Please specify the exact "
                "conversion factor in sq ft or sq m, or use web_search for a specific state's standard."
            )
    return None


# ---------------------------------------------------------------------------
# Public Entry Point & Tool Registration
# ---------------------------------------------------------------------------
class EvalMathSchema(BaseModel):
    expression: str = Field(
        ...,
        description=(
            "Strict math, unit conversion, or date expression. "
            "Examples: '(1200*3)/7', '15% of 2400', '65cm to inches', "
            "'72 F to C', '60 km/h to m/s', 'days between 2026-11-19 and 2027-03-01', "
            "'2026-11-19 + 90 days'."
        ),
    )


def eval_math(expression: str) -> Dict[str, Any]:
    """
    Evaluate a strict math expression, unit conversion, or date calculation.
    """
    if not isinstance(expression, str) or not expression.strip():
        return {"ok": False, "error": "Expression must be a non-empty string."}

    raw = expression.strip()
    if len(raw) > MAX_INPUT_LENGTH:
        return {
            "ok": False,
            "error": f"Input length ({len(raw)} chars) exceeds maximum allowed limit ({MAX_INPUT_LENGTH} chars).",
        }

    # Purposeful Trap 1: Currency
    currency_err = _check_currency_trap(raw)
    if currency_err:
        return {"ok": False, "error": currency_err}

    # Purposeful Trap 2: Region-varying land units
    region_err = _check_region_unit_trap(raw)
    if region_err:
        return {"ok": False, "error": region_err}

    try:
        # Shape 3: Date differences and Date +/- offset
        date_res = _try_eval_date_shape(raw)
        if date_res is not None:
            return date_res

        # Shape 2: Unit conversion ('<val> <unit> to <unit>')
        conv_res = _try_eval_conversion_shape(raw)
        if conv_res is not None:
            return conv_res

        # Shape 1: AST-whitelisted math expression
        return _eval_math_shape(raw)

    except ZeroDivisionError as exc:
        return {"ok": False, "error": str(exc)}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except OverflowError:
        return {"ok": False, "error": "Numeric overflow: result exceeds maximum representable float."}
    except RecursionError:
        return {"ok": False, "error": "Expression nesting too deep."}
    except Exception as exc:
        return {"ok": False, "error": f"Evaluation error: {exc}"}


def register_math_ops_tools(registry: Any) -> None:
    """Register eval_math into the OSIA ToolRegistry."""
    registry.register(
        name="eval_math",
        description=(
            "Evaluate math, unit conversions, or date arithmetic. "
            "Examples: '(1200*3)/7', '15% of 2400', '65cm to inches', "
            "'72 F to C', '60 km/h to m/s', 'days between 2026-11-19 and 2027-03-01', "
            "'2026-11-19 + 90 days'."
        ),
        schema=EvalMathSchema,
        func=eval_math,
        is_destructive=False,
        domain="core",
        parameter_aliases={
            "expr": "expression",
            "query": "expression",
            "q": "expression",
            "input": "expression",
            "math": "expression",
            "formula": "expression",
        },
    )
