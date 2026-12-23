"""Compatibility exports for the shared forward selector."""

from ..core.feature_selection import (
    FeatureTrial,
    ForwardSelectionResult,
    SelectionRound,
    TargetSelection,
    forward_select,
)

__all__ = [
    "FeatureTrial",
    "ForwardSelectionResult",
    "SelectionRound",
    "TargetSelection",
    "forward_select",
]
