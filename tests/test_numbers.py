from finrag.numbers import key_figures


def test_key_figures_ignore_markers_and_years():
    assert key_figures("2,32 euros par action pour l'exercice 2025 [1] [2].") == [2.32]
    assert key_figures("65 168 personnes au 31 décembre 2025") == [65168.0, 31.0]
