import pytest

from calculator import MAX_LENGTH, CalculatorError, calculate, calculator

BIG_A = 12345678901234567890
BIG_B = 98765432109876543210


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3", "5"),
        ("7 - 2", "5"),
        ("6 * 7", "42"),
        ("10 / 4", "2.5"),
        ("2 + 3 * 4", "14"),
        ("2 * 3 + 4", "10"),
        ("10 - 6 / 2", "7"),
        ("(2 + 3) * 4", "20"),
        ("((2 + 3) * (4 - 1))", "15"),
        ("2 * (3 + (4 - 1) * 2)", "18"),
        ("10 - 4 - 3", "3"),
        ("100 / 10 / 2", "5"),
        ("2 - 3 + 4", "3"),
        ("-5 + 2", "-3"),
        ("-(2 + 3)", "-5"),
        ("--5", "5"),
        ("+7", "7"),
        ("2 * -3 + 1", "-5"),
        ("0.1 + 0.2", "0.3"),
        (".5 + .25", "0.75"),
        ("1 / 3 * 3", "1"),
        ("1 / 3", "0.33333333333"),
        ("1 - 1.5", "-0.5"),
        (f"{BIG_A} * {BIG_B}", str(BIG_A * BIG_B)),
        ("-0", "0"),
        ("0 * -5", "0"),
        ("-(2 - 2)", "0"),
    ],
)
def test_calculate_exact_results(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    ["1 / 0", "1 / (2 - 2)", "0 / 0", "1.5 / (-0.5 + 0.5)"],
)
def test_division_by_zero(expression):
    with pytest.raises(CalculatorError, match="Division by zero\\."):
        calculate(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "2 ** 3",
        "2 // 3",
        "1e5",
        "abs(1)",
        "__import__('os')",
        "1,000",
        "",
        "   ",
        "2 +",
        "(1 + 2",
        "1 + 2)",
        "1 2",
        "()",
        "1 + $2",
        "1.",
    ],
)
def test_invalid_expressions(expression):
    with pytest.raises(CalculatorError):
        calculate(expression)


def test_empty_expression_message():
    with pytest.raises(CalculatorError, match="empty"):
        calculate("   ")


def test_expression_too_long():
    with pytest.raises(CalculatorError, match="too long"):
        calculate("1" * (MAX_LENGTH + 1))


def test_expression_at_max_length_is_allowed():
    digits = "1" * MAX_LENGTH
    assert calculate(digits) == digits


def test_deep_nesting_is_a_calculator_error():
    with pytest.raises(CalculatorError, match="nested"):
        calculate("(" * 200)


def test_calculator_tool_invoke():
    assert calculator.invoke({"expression": "6 * 7"}) == "42"
