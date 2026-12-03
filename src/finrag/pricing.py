"""Estimated API cost per answer, from token counts.

Prices are US dollars per million tokens (Anthropic first-party rates, Nov 2026).
Output tokens include thinking tokens, which are billed as output.
"""

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100K tokens
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Unknown models (e.g. local ones) cost 0."""
    price_in, price_out = PRICES_PER_MTOK.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
