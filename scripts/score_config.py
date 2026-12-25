"""Shared class definitions, colors, and posture scoring formula for SpineGuard."""

from __future__ import annotations

CLASS_NAMES: list[str] = [
    "good_posture",        # 0: green box around person (0 mistakes)
    "good_drinking",       # 1: green box around person drinking water upright (0 mistakes)
    "bad_slouching",       # 2: red box around slouched / curved / sunk upper body
    "bad_elbow_on_table",  # 3: orange box per elbow resting on / touching the table
    "bad_hand_on_face",    # 4: magenta box around hand touching / propping face or chin
]

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

GOOD_CLASSES: set[str] = {"good_posture", "good_drinking"}
MISTAKE_CLASSES: set[str] = {
    "bad_slouching",
    "bad_elbow_on_table",
    "bad_hand_on_face",
}

# Start at 1.00 and subtract per detected mistake box (clamped to [0.0, 1.0]).
MISTAKE_PENALTIES: dict[str, float] = {
    "bad_slouching": 0.40,
    "bad_hand_on_face": 0.30,
    "bad_elbow_on_table": 0.20,  # applied per touching elbow (2 elbows = -0.40)
}

# BGR colors for OpenCV visualization
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "good_posture": (50, 205, 50),        # vibrant green
    "good_drinking": (80, 220, 140),      # mint green
    "bad_slouching": (40, 40, 240),       # red
    "bad_elbow_on_table": (30, 30, 245),  # red (elbow-on-table alert)
    "bad_hand_on_face": (220, 50, 220),   # magenta
}


def compute_posture_score(
    class_labels: list[str],
    person_present: bool = True,
) -> float | None:
    """Compute posture score in [0.0, 1.0] starting from 1.0 and deducting per mistake.

    Returns None when no person is in the frame so empty frames do not drag down
    a rolling average.
    """
    if not person_present and not class_labels:
        return None

    penalty = sum(MISTAKE_PENALTIES.get(lbl, 0.0) for lbl in class_labels)
    return round(max(0.0, min(1.0, 1.0 - penalty)), 3)
