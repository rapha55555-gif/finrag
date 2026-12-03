"""Estimated API cost per answer, from token counts.

Prices are US dollars per million tokens, first-party list prices read in December 2026
(Anthropic and Mistral pricing pages). Check them before quoting a cost.
Output tokens include thinking tokens, which are billed as output.
"""

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100K tokens
    "mistral-large": (0.70, 2.10),  # Mistral Large 4
    "mistral-small": (0.15, 0.60),  # Mistral Small 4
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Price by model family: `mistral-large-4-0` is billed as `mistral-large`.

    Unknown models (e.g. local ones) cost 0.
    """
    families = [name for name in PRICES_PER_MTOK if model.startswith(name)]
    if not families:
        return 0.0
    price_in, price_out = PRICES_PER_MTOK[max(families, key=len)]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
