"""
Centralized UI theme, color palette (Light & Dark mode tuples),
typography, and spacing tokens for CustomTkinter and ttk.Treeview.
"""

from __future__ import annotations

from tkinter import ttk
import customtkinter as ctk

# Color tokens: (light_mode_hex, dark_mode_hex)
COLORS = {
    "sidebar_bg": ("#0F172A", "#020617"),
    "sidebar_hover": ("#1E293B", "#1E293B"),
    "sidebar_active": ("#2563EB", "#2563EB"),
    "sidebar_text": ("#CBD5E1", "#CBD5E1"),
    "sidebar_text_active": ("#FFFFFF", "#FFFFFF"),
    "bg_main": ("#F1F5F9", "#0B1120"),
    "card_bg": ("#FFFFFF", "#111827"),
    "card_alt": ("#F8FAFC", "#1E293B"),
    "border": ("#E2E8F0", "#1F2937"),
    "text_primary": ("#0F172A", "#F8FAFC"),
    "text_secondary": ("#475569", "#94A3B8"),
    "text_muted": ("#64748B", "#64748B"),
    "primary": ("#2563EB", "#3B82F6"),
    "primary_hover": ("#1D4ED8", "#2563EB"),
    "success": ("#10B981", "#10B981"),
    "success_hover": ("#059669", "#059669"),
    "success_soft": ("#ECFDF5", "#064E3B"),
    "warning": ("#F59E0B", "#F59E0B"),
    "warning_soft": ("#FFFBEB", "#78350F"),
    "danger": ("#EF4444", "#EF4444"),
    "danger_hover": ("#DC2626", "#DC2626"),
    "danger_soft": ("#FEF2F2", "#7F1D1D"),
    "info": ("#0EA5E9", "#38BDF8"),
    "info_soft": ("#F0F9FF", "#0C4A6E"),
    "purple": ("#7C3AED", "#8B5CF6"),
    "purple_soft": ("#F5F3FF", "#4C1D95"),
}

FONT_FAMILY = "Segoe UI"


def font(size: int = 13, weight: str = "normal") -> ctk.CTkFont:
    """Create a consistent CustomTkinter font object."""
    return ctk.CTkFont(family=FONT_FAMILY, size=size, weight=weight)


def configure_treeview_theme(appearance_mode: str = "light") -> None:
    """Style ttk.Treeview tables to blend seamlessly with CustomTkinter."""
    is_dark = appearance_mode.lower() == "dark"
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass

    bg = "#111827" if is_dark else "#FFFFFF"
    fg = "#F1F5F9" if is_dark else "#0F172A"
    header_bg = "#1E293B" if is_dark else "#EFF6FF"
    header_fg = "#F8FAFC" if is_dark else "#1E3A8A"
    sel_bg = "#2563EB"
    border_c = "#1F2937" if is_dark else "#E2E8F0"

    style.configure(
        "App.Treeview",
        background=bg,
        foreground=fg,
        fieldbackground=bg,
        rowheight=32,
        borderwidth=0,
        relief="flat",
        font=(FONT_FAMILY, 10),
    )
    style.map(
        "App.Treeview",
        background=[("selected", sel_bg)],
        foreground=[("selected", "#FFFFFF")],
    )
    style.configure(
        "App.Treeview.Heading",
        background=header_bg,
        foreground=header_fg,
        borderwidth=0,
        relief="flat",
        padding=(8, 8),
        font=(FONT_FAMILY, 10, "bold"),
    )
    style.map(
        "App.Treeview.Heading",
        background=[("active", "#DBEAFE" if not is_dark else "#334155")],
    )
    style.layout("App.Treeview", [("App.Treeview.treearea", {"sticky": "nswe"})])
    style.configure("App.Vertical.TScrollbar", background=border_c, troughcolor=bg, borderwidth=0)
