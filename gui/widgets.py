"""
Reusable CustomTkinter widgets: StatCard, PageHeader, DataTable (styled Treeview),
and StatusBanner for inline alerts.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import customtkinter as ctk

from gui.styles import COLORS, font


class PageHeader(ctk.CTkFrame):
    """Consistent top header bar inside each page with title, subtitle, and optional actions."""

    def __init__(self, master: Any, title: str, subtitle: str = "", **kwargs) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.grid_columnconfigure(0, weight=1)

        left = ctk.CTkFrame(self, fg_color="transparent")
        left.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            left,
            text=title,
            font=font(22, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(anchor="w")

        if subtitle:
            ctk.CTkLabel(
                left,
                text=subtitle,
                font=font(12),
                text_color=COLORS["text_secondary"],
                anchor="w",
            ).pack(anchor="w", pady=(2, 0))

        self.actions_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.actions_frame.grid(row=0, column=1, sticky="e")


class StatCard(ctk.CTkFrame):
    """KPI summary card displaying an icon badge, label, big number, and caption."""

    def __init__(
        self,
        master: Any,
        title: str,
        value: str = "0",
        caption: str = "",
        icon_text: str = "●",
        accent_color: Tuple[str, str] = COLORS["primary"],
        soft_bg: Tuple[str, str] = COLORS["info_soft"],
        **kwargs,
    ) -> None:
        super().__init__(
            master,
            fg_color=COLORS["card_bg"],
            corner_radius=14,
            border_width=1,
            border_color=COLORS["border"],
            **kwargs,
        )
        self.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 4))
        top.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            top,
            text=title,
            font=font(12, "bold"),
            text_color=COLORS["text_secondary"],
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        badge = ctk.CTkLabel(
            top,
            text=icon_text,
            width=36,
            height=36,
            corner_radius=10,
            fg_color=soft_bg,
            text_color=accent_color,
            font=font(16, "bold"),
        )
        badge.grid(row=0, column=1, sticky="e")

        self.value_label = ctk.CTkLabel(
            self,
            text=value,
            font=font(30, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        )
        self.value_label.grid(row=1, column=0, sticky="w", padx=18, pady=(0, 2))

        self.caption_label = ctk.CTkLabel(
            self,
            text=caption,
            font=font(11),
            text_color=COLORS["text_muted"],
            anchor="w",
        )
        self.caption_label.grid(row=2, column=0, sticky="w", padx=18, pady=(0, 14))

        accent_bar = ctk.CTkFrame(self, height=4, corner_radius=2, fg_color=accent_color)
        accent_bar.grid(row=3, column=0, sticky="ew", padx=18, pady=(0, 10))

    def set_value(self, value: str, caption: Optional[str] = None) -> None:
        self.value_label.configure(text=str(value))
        if caption is not None:
            self.caption_label.configure(text=caption)


class StatusBanner(ctk.CTkFrame):
    """Inline notification bar supporting info, success, warning, and error states."""

    def __init__(self, master: Any, **kwargs) -> None:
        super().__init__(
            master,
            fg_color=COLORS["info_soft"],
            corner_radius=10,
            border_width=1,
            border_color=COLORS["border"],
            **kwargs,
        )
        self.label = ctk.CTkLabel(
            self,
            text="",
            font=font(12, "bold"),
            text_color=COLORS["info"],
            anchor="w",
            wraplength=760,
            justify="left",
        )
        self.label.pack(fill="x", padx=14, pady=9)
        self._visible = False

    def show(self, message: str, level: str = "info") -> None:
        palette = {
            "info": (COLORS["info_soft"], COLORS["info"]),
            "success": (COLORS["success_soft"], COLORS["success"]),
            "warning": (COLORS["warning_soft"], COLORS["warning"]),
            "error": (COLORS["danger_soft"], COLORS["danger"]),
        }
        bg, fg = palette.get(level, palette["info"])
        self.configure(fg_color=bg, border_color=fg)
        self.label.configure(text=message, text_color=fg)
        if not self._visible:
            self.pack(fill="x", pady=(0, 10))
            self._visible = True

    def clear(self) -> None:
        if self._visible:
            self.pack_forget()
            self._visible = False


class DataTable(ctk.CTkFrame):
    """
    Scrollable, sortable tabular view built on ttk.Treeview.
    Supports row selection, double-click callback, and alternating stripe styling.
    """

    def __init__(
        self,
        master: Any,
        columns: Sequence[Tuple[str, str, int, str]],
        on_select: Optional[Callable[[Optional[Dict[str, Any]]], None]] = None,
        on_double_click: Optional[Callable[[Dict[str, Any]], None]] = None,
        height: int = 12,
        **kwargs,
    ) -> None:
        """
        columns: list of (column_id, heading_text, pixel_width, anchor)
        """
        super().__init__(
            master,
            fg_color=COLORS["card_bg"],
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border"],
            **kwargs,
        )
        self.columns_meta = list(columns)
        self.col_ids = [c[0] for c in self.columns_meta]
        self.on_select = on_select
        self.on_double_click = on_double_click
        self._row_data: Dict[str, Dict[str, Any]] = {}
        self._sort_reverse: Dict[str, bool] = {}

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.tree = ttk.Treeview(
            self,
            columns=self.col_ids,
            show="headings",
            style="App.Treeview",
            height=height,
            selectmode="browse",
        )

        for col_id, heading, width, anchor in self.columns_meta:
            self.tree.heading(
                col_id,
                text=heading,
                anchor=anchor,
                command=lambda cid=col_id: self._sort_by(cid),
            )
            self.tree.column(col_id, width=width, minwidth=max(60, width // 2), anchor=anchor, stretch=True)

        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=(6, 0))
        vsb.grid(row=0, column=1, sticky="ns", pady=(6, 0), padx=(0, 4))
        hsb.grid(row=1, column=0, sticky="ew", padx=(6, 0), pady=(0, 4))

        self._apply_stripe_tags()

        self.tree.bind("<<TreeviewSelect>>", self._handle_select)
        self.tree.bind("<Double-1>", self._handle_double_click)

    def _apply_stripe_tags(self) -> None:
        is_dark = ctk.get_appearance_mode().lower() == "dark"
        self.tree.tag_configure("odd", background="#1E293B" if is_dark else "#F8FAFC")
        self.tree.tag_configure("even", background="#111827" if is_dark else "#FFFFFF")
        self.tree.tag_configure("present", foreground="#34D399" if is_dark else "#059669")
        self.tree.tag_configure("absent", foreground="#F87171" if is_dark else "#DC2626")

    def refresh_theme(self) -> None:
        self._apply_stripe_tags()

    def set_rows(self, rows: Iterable[Dict[str, Any]]) -> None:
        """Replace all rows in the table."""
        self.tree.delete(*self.tree.get_children())
        self._row_data.clear()
        self._apply_stripe_tags()

        for idx, row in enumerate(rows):
            values = [row.get(cid, "") for cid in self.col_ids]
            tags = ["odd" if idx % 2 else "even"]
            status_val = str(row.get("status", row.get("Status", ""))).lower()
            if status_val in ("present", "late"):
                tags.append("present")
            elif status_val == "absent":
                tags.append("absent")
            iid = self.tree.insert("", tk.END, values=values, tags=tuple(tags))
            self._row_data[iid] = dict(row)

    def get_selected_row(self) -> Optional[Dict[str, Any]]:
        sel = self.tree.selection()
        if not sel:
            return None
        return self._row_data.get(sel[0])

    def _handle_select(self, _event) -> None:
        if self.on_select:
            self.on_select(self.get_selected_row())

    def _handle_double_click(self, _event) -> None:
        row = self.get_selected_row()
        if row and self.on_double_click:
            self.on_double_click(row)

    def _sort_by(self, col_id: str) -> None:
        reverse = self._sort_reverse.get(col_id, False)
        items = list(self._row_data.items())

        def sort_key(pair):
            val = pair[1].get(col_id, "")
            try:
                return (0, float(val))
            except (ValueError, TypeError):
                return (1, str(val).lower())

        items.sort(key=sort_key, reverse=reverse)
        self._sort_reverse[col_id] = not reverse
        self.set_rows([row for _iid, row in items])
