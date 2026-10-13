"""A released cube must be stably on the table near the requested destination."""
from control.sim.record_demo import placement_score


def test_placement_accepts_settled_cube():
    assert placement_score([0,0,.7675],[0,0,0],[0,0],True,False)['success']


def test_placement_rejects_wrong_location_fall_motion_and_held_cube():
    cases=[([.03,0,.7675],[0,0,0],True,False),
           ([0,0,.78],[0,0,0],True,False),
           ([0,0,.7675],[.02,0,0],True,False),
           ([0,0,.7675],[0,0,0],False,False),
           ([0,0,.7675],[0,0,0],True,True)]
    for position,velocity,table,robot in cases:
        assert not placement_score(position,velocity,[0,0],table,robot)['success']
