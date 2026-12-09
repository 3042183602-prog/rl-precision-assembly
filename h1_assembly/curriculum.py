"""Three-stage behavioural curriculum on top of the five geometric levels.

The task book asks for a search -> coarse-align -> fine-insert curriculum plus domain
randomisation. The five M2.2.1 bore diameters (L0..L4) are a GEOMETRIC ladder and are
NOT the three behavioural stages by themselves; each stage below pairs a bore range
with the initial-offset range that makes that behaviour necessary, and the promotion
rule is driven by measured task success, not by episode count.

Stage semantics (each keeps the SAME success criterion as evaluation):
  search      L0/L1 bores (5.0/3.0 mm) with offsets up to 15 mm: the peg starts far
              from the bore, so the policy must locate and centre it.
  coarse      L2 bore (1.0 mm) with offsets up to 6 mm: centring must be accurate
              before contact or the fixture is hit.
  fine        L3/L4 bores (0.5/0.25 mm) with offsets up to 2 mm: the peg must stay
              aligned through contact and insert without jamming.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .dr import DRConfig


@dataclass
class Stage:
    name: str
    levels: tuple[str, ...]
    lateral_offset_m: float
    tilt_deg: float = 0.0
    start_height_m: float = 0.070
    max_steps: int = 150
    promote_success_rate: float = 0.60
    demote_success_rate: float = 0.15
    window: int = 20

    def dr(self) -> DRConfig:
        return DRConfig(name="curriculum_" + self.name, enabled=self.lateral_offset_m > 0.0,
                        lateral_offset_m=(0.0, self.lateral_offset_m),
                        tilt_deg=(0.0, self.tilt_deg),
                        start_height_m=(self.start_height_m, self.start_height_m))


DEFAULT_STAGES: tuple[Stage, ...] = (
    Stage("search", ("L0", "L1"), lateral_offset_m=0.015, tilt_deg=0.5, start_height_m=0.090),
    Stage("coarse", ("L2",), lateral_offset_m=0.006, tilt_deg=1.0, start_height_m=0.080),
    Stage("fine", ("L3", "L4"), lateral_offset_m=0.002, tilt_deg=1.5, start_height_m=0.070),
)


class CurriculumController:
    """Success-rate driven promotion/demotion over a list of stages.

    Pure logic (no treadmill of a simulator), so it is unit tested directly.
    """

    def __init__(self, stages: tuple[Stage, ...] = DEFAULT_STAGES, start_index: int = 0):
        self.stages = tuple(stages)
        self.index = int(start_index)
        self.results: list[bool] = []
        self.history: list[dict] = []

    @property
    def stage(self) -> Stage:
        return self.stages[self.index]

    def record(self, success: bool) -> dict | None:
        """Record one episode outcome; return a transition dict when the stage changes."""
        self.results.append(bool(success))
        st = self.stage
        if len(self.results) < st.window:
            return None
        rate = float(sum(self.results[-st.window:]) / st.window)
        action = None
        if rate >= st.promote_success_rate and self.index + 1 < len(self.stages):
            action = "promote"
            self.index += 1
        elif rate <= st.demote_success_rate and self.index > 0:
            action = "demote"
            self.index -= 1
        if action is None:
            return None
        rec = {"action": action, "from": st.name, "to": self.stage.name,
               "success_rate": round(rate, 4), "window": st.window}
        self.history.append(rec)
        self.results = []
        return rec

    def state(self) -> dict:
        return {"stage_index": self.index, "stage": self.stage.name,
                "completed_stages": [s.name for s in self.stages[:self.index]],
                "history": list(self.history),
                "recent_success_rate": (round(sum(self.results) / len(self.results), 4)
                                        if self.results else None)}
