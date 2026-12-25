"""Deterministic calculator for the published GENTS US order rewards."""

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from langchain_core.tools import tool


@tool
def calculate_gents_rewards(
    subtotal_usd: float,
    is_us_order: bool = False,
) -> str:
    """Calculate rewards from an original merchandise subtotal in USD.

    Set is_us_order=True only when the customer has confirmed the order ships
    within the United States. Never assume the customer's shipping country.
    """
    try:
        subtotal = Decimal(str(subtotal_usd))
        if not subtotal.is_finite() or subtotal < 0:
            return "Please provide a valid non-negative order subtotal."
    except (InvalidOperation, TypeError, ValueError):
        return "Invalid order subtotal."

    if not is_us_order:
        return (
            "GENTS' published rewards apply to US orders. Please confirm whether "
            "the order ships within the United States before calculating eligibility."
        )

    rewards: list[str] = []
    discount = Decimal("0.00")
    if subtotal >= Decimal("20"):
        rewards.append("Free US shipping")
    if subtotal >= Decimal("25"):
        discount = (subtotal * Decimal("0.25")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        rewards.append("25% off the order")
    if subtotal >= Decimal("60"):
        rewards.append("Free travel bag and a bar of Arctic Breeze body soap")
    if subtotal >= Decimal("100"):
        rewards.append("Free GENTS watch")

    thresholds = [
        (Decimal("20"), "free US shipping"),
        (Decimal("25"), "25% off the order"),
        (Decimal("60"), "free travel bag and Arctic Breeze body soap"),
        (Decimal("100"), "free GENTS watch"),
    ]
    next_reward = next(
        (f"Spend ${amount - subtotal:.2f} more to unlock {label}." for amount, label in thresholds if subtotal < amount),
        "All published reward thresholds have been reached.",
    )
    rewards_text = "\n".join(f"- {reward}" for reward in rewards) or "- No rewards unlocked yet."
    final_subtotal = subtotal - discount

    return (
        "GENTS REWARDS CALCULATION\n"
        f"Original merchandise subtotal: ${subtotal:.2f}\n"
        "Order type: US order (confirmed)\n\n"
        f"Eligible rewards:\n{rewards_text}\n\n"
        f"25% discount amount: ${discount:.2f}\n"
        f"Estimated merchandise subtotal after discount: ${final_subtotal:.2f}\n"
        f"Next reward: {next_reward}\n\n"
        "Rewards are stated to apply automatically. Thresholds use the original "
        "order subtotal before tax and shipping. Shopify checkout confirms the final application."
    )
