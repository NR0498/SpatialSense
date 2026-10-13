import pytest
from control.sim.compare_sweeps import metrics, read_rows


def test_rejection_is_not_zero_error_or_missing_sign():
    result=metrics([{'after_world_dx_cm':-2}, {'after_world_dx_cm':4},
                    {'after_world_dx_cm':None}], 'after_')
    assert result['world_dx_cm']['n']==2
    assert result['world_dx_cm']['mean']==1
    assert result['world_dx_cm']['mean_absolute']==3
    assert result['world_dx_cm']['max_absolute']==4
    assert metrics([{'after_world_dx_cm':None}], 'after_')=={}


def test_duplicate_scene_ids_are_rejected(tmp_path):
    (tmp_path/'rgbd-results.csv').write_text('id,status\nP01,ok\nP01,ok\n')
    with pytest.raises(ValueError,match='Duplicate'):read_rows(tmp_path)
