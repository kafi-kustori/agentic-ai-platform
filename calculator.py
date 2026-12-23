"""Exact arithmetic calculator tool, parsed without eval."""

import re
from decimal import Decimal, localcontext
from fractions import Fraction

from langchain_core.tools import StructuredTool, ToolException

MAX_LENGTH = 200
MAX_DEPTH = 100

_TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d+)?|\.\d+)|([()+\-*/]))")
_NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")

_DESCRIPTION = (
    "Evaluate an arithmetic expression exactly. Supports numbers, + - * / and "
    'parentheses, for example "(12.5 + 3) * 4".'
)


class CalculatorError(ToolException):
    """Raised when an expression cannot be evaluated."""


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(expression):
        match = _TOKEN.match(expression, pos)
        if match is None:
            rest = expression[pos:].lstrip()
            if not rest:
                break
            raise CalculatorError(f"Invalid character: {rest[0]!r}.")
        number, symbol = match.groups()
        tokens.append(number or symbol)
        pos = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser that evaluates while parsing."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.depth = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise CalculatorError("Unexpected end of expression.")
        self.pos += 1
        return token

    def parse(self) -> Fraction:
        value = self.expression()
        token = self.peek()
        if token == ")":
            raise CalculatorError("Unbalanced parentheses.")
        if token is not None:
            raise CalculatorError(f"Unexpected token: {token!r}.")
        return value

    def expression(self) -> Fraction:
        value = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            right = self.term()
            value = value + right if op == "+" else value - right
        return value

    def term(self) -> Fraction:
        value = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()
            right = self.unary()
            if op == "*":
                value *= right
            else:
                if right == 0:
                    raise CalculatorError("Division by zero.")
                value /= right
        return value

    def unary(self) -> Fraction:
        signs = 0
        while self.peek() in ("+", "-"):
            if self.take() == "-":
                signs += 1
        value = self.primary()
        return -value if signs % 2 else value

    def primary(self) -> Fraction:
        token = self.take()
        if token == "(":
            self.depth += 1
            if self.depth > MAX_DEPTH:
                raise CalculatorError("Expression is nested too deeply.")
            value = self.expression()
            if self.peek() != ")":
                raise CalculatorError("Unbalanced parentheses.")
            self.take()
            self.depth -= 1
            return value
        if token == ")":
            raise CalculatorError("Unbalanced parentheses.")
        if _NUMBER.fullmatch(token) is None:
            raise CalculatorError(f"Unexpected token: {token!r}.")
        return Fraction(token)


def _format(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    integer_part = abs(value.numerator) // value.denominator
    precision = len(str(integer_part)) + 10
    with localcontext() as context:
        context.prec = precision
        decimal = Decimal(value.numerator) / Decimal(value.denominator)
    text = format(decimal, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", ""):
        return "0"
    return text


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression exactly and return the result."""
    if len(expression) > MAX_LENGTH:
        raise CalculatorError(f"Expression is too long (maximum {MAX_LENGTH} characters).")
    tokens = _tokenize(expression)
    if not tokens:
        raise CalculatorError("Expression is empty.")
    return _format(_Parser(tokens).parse())


calculator = StructuredTool.from_function(
    calculate,
    name="calculator",
    description=_DESCRIPTION,
    handle_tool_error=True,
)
