"""Every shipped flight plan loads cleanly and passes the dry run; bring-up plans pass at stick_max 0.2."""
from pathlib import Path

import pytest

from tello_core.control import ControlConfig
from tello_core.dry_run import dry_run
from tello_core.executor import ExecutorConfig
from tello_core.plan import load_plan
from tello_core.safety import Box

PLANS_DIR = Path(__file__).parent.parent / "plans"
SOFT = Box(-2.0, 2.0, -2.0, 2.0, 0.5, 2.0)
HARD = Box(-2.5, 2.5, -2.5, 2.5, 0.2, 2.5)


@pytest.mark.parametrize("path", sorted(PLANS_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_all_shipped_plans_pass_dry_run(path):
    plan = load_plan(path)
    cfg = ExecutorConfig(control=ControlConfig(stick_max=(0.4, 0.4, 0.4, 0.4), cmd_delay=0.7))
    rep = dry_run(plan, SOFT, HARD, exec_cfg=cfg)
    assert rep.ok, rep.problems


@pytest.mark.parametrize("name", ["bringup_hover.yaml", "bringup_signs.yaml", "bringup_sync.yaml"])
def test_bringup_plans_pass_at_0_2_stick_limit(name):
    plan = load_plan(PLANS_DIR / name)
    assert all(v <= 0.2 for v in plan.stick_max)
    cfg = ExecutorConfig(control=ControlConfig(stick_max=(0.2, 0.2, 0.2, 0.2), cmd_delay=0.7))
    rep = dry_run(plan, SOFT, HARD, exec_cfg=cfg)
    assert rep.ok, rep.problems
