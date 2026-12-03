import pytest

from finrag.numbers import answer_has_figures, decimals, key_figures, parse_figures


def test_key_figures_ignore_markers_and_years():
    assert key_figures("2,32 euros par action pour l'exercice 2025 [1] [2].") == [2.32]
    assert key_figures("65 168 personnes au 31 décembre 2025") == [65168.0, 31.0]


def test_parse_figures_keeps_the_decimals_as_written():
    figures = parse_figures("2,6 G$ et 2 558 M$, soit 1,234.50")
    assert figures == [(2.6, 1), (2558.0, 0), (1234.5, 2)]


def test_decimals_of_a_reference():
    assert [decimals(v) for v in (2.6, 26940.0, 30.8, 10453.5, 0.32)] == [1, 0, 1, 1, 2]


@pytest.mark.parametrize(
    ("expected", "answer", "ok"),
    [
        ([1234.5], "1,2345 milliard d'euros", True),  # any scale
        ([1234.5], "1 235 M€", True),  # within 1 %
        ([1234.5], "1 300 M€", False),
        # TotalEnergies: the reference is the rounded key figure, the answer the exact line
        ([2.6], "2 558 M$", True),
        ([2.6], "2 500 M$", False),  # rounds to 2,5, not 2,6
        ([30.8], "30,8 %", True),
        ([30.8], "31 %", True),  # within 1 %
        ([30.8], "30 %", False),  # less precise than the reference and more than 1 % off
        ([5.0], "4,6 %", False),  # one significant digit: rounding is not enough
        ([1563.0], "2 milliards d'euros", False),
        ([], "anything", True),
    ],
)
def test_answer_has_figures(expected, answer, ok):
    assert answer_has_figures(expected, answer) is ok
