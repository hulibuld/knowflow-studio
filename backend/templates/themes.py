"""Editorial themes for KnowFlow Studio 5+1 cognitive primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class RenderTheme:
    theme_id: str
    bg_primary: str
    bg_surface: str
    bg_subtle: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent_primary: str
    accent_secondary: str
    border_color: str
    chart_palette: tuple[str, ...]
    badge_bg: str
    badge_text: str


THEMES: Dict[str, RenderTheme] = {
    "editorial_light": RenderTheme(
        theme_id="editorial_light",
        bg_primary="#F7F5F0",
        bg_surface="#FFFFFF",
        bg_subtle="#EFECE4",
        text_primary="#18181B",
        text_secondary="#3F3F46",
        text_muted="#71717A",
        accent_primary="#B91C1C",
        accent_secondary="#1D4ED8",
        border_color="#E4E1D8",
        chart_palette=("#B91C1C", "#1D4ED8", "#0F766E", "#D97706", "#4338CA", "#6D28D9"),
        badge_bg="rgba(24, 24, 27, 0.78)",
        badge_text="#F4F4F5",
    ),
    "editorial_dark": RenderTheme(
        theme_id="editorial_dark",
        bg_primary="#0F1115",
        bg_surface="#171A21",
        bg_subtle="#1E232D",
        text_primary="#F4F4F5",
        text_secondary="#D4D4D8",
        text_muted="#A1A1AA",
        accent_primary="#F59E0B",
        accent_secondary="#38BDF8",
        border_color="#2A303C",
        chart_palette=("#F59E0B", "#38BDF8", "#34D399", "#FB7185", "#A78BFA", "#FBBF24"),
        badge_bg="rgba(15, 17, 21, 0.84)",
        badge_text="#F4F4F5",
    ),
    "slate_news": RenderTheme(
        theme_id="slate_news",
        bg_primary="#F1F5F9",
        bg_surface="#FFFFFF",
        bg_subtle="#E2E8F0",
        text_primary="#0F172A",
        text_secondary="#334155",
        text_muted="#64748B",
        accent_primary="#0369A1",
        accent_secondary="#0F766E",
        border_color="#CBD5E1",
        chart_palette=("#0369A1", "#0F766E", "#D97706", "#BE123C", "#4F46E5", "#0284C7"),
        badge_bg="rgba(15, 23, 42, 0.80)",
        badge_text="#F8FAFC",
    ),
}


def resolve_theme(theme_id: str | None) -> RenderTheme:
    key = (theme_id or "editorial_light").strip().lower()
    return THEMES.get(key, THEMES["editorial_light"])
