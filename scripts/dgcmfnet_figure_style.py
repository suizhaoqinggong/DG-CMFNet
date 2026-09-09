"""Shared visual tokens for the DG-CMFNet architecture figure family."""

from __future__ import annotations

SVG_FONT_STACK = "'Arial', 'Helvetica', 'DejaVu Sans', sans-serif"
MPL_FONT_STACK = ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"]

PALETTE = {
    "ink": "#20272C",
    "muted": "#6B7378",
    "line": "#A6ADB0",
    "white": "#FFFFFF",
    "blue": "#447B9F",
    "blue_pale": "#EDF3F6",
    "green": "#3F705B",
    "green_pale": "#EEF4F0",
    "purple": "#62577F",
    "purple_pale": "#F1EFF5",
    "amber": "#9A6824",
    "amber_pale": "#F8F1E5",
    "coral": "#B45F52",
    "coral_pale": "#F6EEEB",
    "teal": "#397B78",
    "teal_pale": "#EAF3F2",
    "rose": "#A55C72",
    "rose_pale": "#F6EDF0",
}

MODALITY_COLORS = {
    "T1": "#447DA6",
    "T1ce": "#6E956B",
    "T2": "#7A6A99",
    "FLAIR": "#BC784B",
}

MODALITY_PALES = {
    "T1": PALETTE["blue_pale"],
    "T1ce": PALETTE["green_pale"],
    "T2": PALETTE["purple_pale"],
    "FLAIR": PALETTE["amber_pale"],
}
