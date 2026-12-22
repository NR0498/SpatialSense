import pytest
from control.sim.geometry_pick import specifications,score_settle


def test_balanced_random_holdout_is_distinct_and_repeatable():
    dev=specifications(8,2026101501);held=specifications(28,2026101502)
    assert held==specifications(28,2026101502)
    assert len({tuple(s['xy']) for s in held})==28
    assert not {tuple(s['xy']) for s in dev}&{tuple(s['xy']) for s in held}
    assert {s['color'] for s in held}=={'red','green','blue'}
    assert all(sum(s['kind']==kind for s in held)==7 for kind in {s['kind'] for s in held})


def test_settle_requires_all_samples_and_released_table_contact():
    good=dict(xy_error_m=.01,height_error_m=.001,speed_m_s=.001,table_contact=True,robot_contact=False)
    assert score_settle([good.copy() for _ in range(240)])['success']
    for key,value in [('xy_error_m',.03),('height_error_m',.005),('speed_m_s',.02),('table_contact',False),('robot_contact',True)]:
        samples=[good.copy() for _ in range(240)];samples[10][key]=value
        assert not score_settle(samples)['success']
    with pytest.raises(ValueError):score_settle([good]*239)
