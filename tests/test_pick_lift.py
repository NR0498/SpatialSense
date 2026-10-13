import pytest
from control.sim.pick_lift import score_hold


def hold(height=.83,links=(4,6)):
    return [dict(cube_world_m=[0,0,height],finger_links=list(links)) for _ in range(240)]


def test_success_requires_sustained_lift_and_two_jaw_contact():
    assert score_hold(hold(),.7675,.02)['success']
    assert not score_hold(hold(links=(4,)),.7675,.02)['success']
    assert not score_hold(hold(),.7675,.1)['success']
    bounce=hold();bounce[-1]['cube_world_m'][2]=.77
    assert not score_hold(bounce,.7675,.02)['success']
    with pytest.raises(ValueError):score_hold(hold()[:239],.7675,.02)
