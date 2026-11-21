"""
AgriTrend Analytics - Utility: UI Helpers & Formatters
Formatters for Indian Rupees, numbers, percentages, dates, and custom UI components.
"""

from typing import Union


def format_rupees(val: Union[int, float, None], decimals: int = 2) -> str:
    """Formats numeric value into Indian Rupee string (e.g. ₹ 2,450.00)."""
    if val is None or val != val:  # check NaN
        return "₹ 0.00"
    try:
        val = float(val)
        if decimals == 0:
            return f"₹ {val:,.0f}"
        return f"₹ {val:,.{decimals}f}"
    except (ValueError, TypeError):
        return "₹ 0.00"


def format_number(val: Union[int, float, None]) -> str:
    """Formats integer with commas."""
    if val is None or val != val:
        return "0"
    try:
        return f"{int(val):,}"
    except (ValueError, TypeError):
        return "0"


def format_percentage(val: Union[int, float, None], show_sign: bool = True) -> str:
    """Formats percentage float (e.g. +14.2% or -3.5%)."""
    if val is None or val != val:
        return "0.0%"
    try:
        val = float(val)
        sign = "+" if (val > 0 and show_sign) else ""
        return f"{sign}{val:.2f}%"
    except (ValueError, TypeError):
        return "0.0%"


def render_badge(text: str, badge_type: str = "primary") -> str:
    """Generates styled HTML badge tag."""
    type_class = f"badge-{badge_type}"
    return f'<span class="badge-tag {type_class}">{text}</span>'


def render_kpi_card(label: str, value: str, subtext: str = "") -> str:
    """Generates HTML snippet for a KPI card."""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-subtext">{subtext}</div>
    </div>
    """


def render_alert(text: str, alert_type: str = "info") -> str:
    """Generates styled HTML alert banner."""
    return f"""
    <div class="alert-box alert-{alert_type}">
        <div>{text}</div>
    </div>
    """
