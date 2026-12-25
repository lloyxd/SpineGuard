# SpineGuard Annotation Rubric

## Multi-Box Labeling Design

SpineGuard uses a **multi-box object detection schema** (YOLO format) so the model learns localized visual cues for each posture violation rather than relying on a single coarse label:

- **Good Posture (0 mistakes):**
  - **0 mistake boxes**
  - **1 green bounding box** around the person labeled `good_posture` (or `good_drinking` when holding/drinking from a cup or bottle while sitting upright).
- **Bad Posture (1 or more mistakes):**
  - **No green box**
  - **1 bounding box per visible mistake:**
    - `bad_slouching`: Head/shoulders slumped or sunk down, hunched forward, curved torso, or leaning sideways.
    - `bad_elbow_on_table`: One box per elbow resting on or touching the desk edge (1 elbow = 1 box, both elbows = 2 boxes). Elbows must remain behind/off the table edge; hands/wrists reaching forward onto the desk are fine.
    - `bad_hand_on_face`: Hand, fingers, or fist touching, resting on, or propping up the face, chin, jaw, mouth, or cheek (not holding a bottle/cup to drink).
- **Empty Frame (`no_person`):**
  - **0 bounding boxes** (empty YOLO `.txt` label file — serves as a negative/background sample).

## Posture Score Formula

Each frame where a person is present starts at **`1.00`** and subtracts a fixed penalty per detected mistake box (clamped to `[0.00, 1.00]`):

| Class ID | Class Name | Role | Score Penalty |
|---:|---|---|---:|
| `0` | `good_posture` | Upright back, elbows off table, hands away from face | `0.00` |
| `1` | `good_drinking` | Upright posture while drinking from bottle/cup | `0.00` |
| `2` | `bad_slouching` | Slouched, hunched, sunk, or leaning torso | `-0.40` |
| `3` | `bad_elbow_on_table` | Per elbow touching/resting on the desk edge | `-0.20` each |
| `4` | `bad_hand_on_face` | Hand touching or propping face/chin | `-0.30` |

Frames with `no_person` return `None` and are excluded from the live rolling average so stepping away from your desk does not lower your score.
