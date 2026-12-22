import numpy as np
import pytest
from control.sim.scene import TabletopScene
from control.sim.selection_sweep import classify_selection,make_trials


def test_identity_distinguishes_distractor_and_merged_mask():
    ids=np.array([[1,1,2,2],[1,1,2,2],[3,3,3,3]])
    objects=[dict(body_id=1,label='red cube',target=True),dict(body_id=2,label='blue cube',target=False)]
    assert classify_selection({'status':'ok'},ids==1,ids,objects)['category']=='correct_selection'
    assert classify_selection({'status':'ok'},ids==2,ids,objects)['category']=='wrong_object_selection'
    assert classify_selection({'status':'ok'},ids==3,ids,objects)['reason']=='no_unambiguous_object_association'
    assert classify_selection({'status':'no_detection'},None,ids,objects)['category']=='no_detection'
    # A giant mask touching both cubes must not count as a correct identity.
    assert classify_selection({'status':'ok'},np.ones_like(ids,dtype=bool),ids,objects)['category']=='no_detection'


def test_randomized_sets_include_attribute_distractors():
    trials=make_trials(20261014)
    assert trials==make_trials(20261014)
    assert len(trials)==20 and {len(t) for t in trials}=={2,3,4}
    for objects in trials:
        assert sum(o['target'] for o in objects)==1
        assert any(o['color']=='red' or o['shape']=='cube' for o in objects if not o['target'])
        for i,a in enumerate(objects):
            for b in objects[i+1:]:assert np.linalg.norm(np.array(a['xy'])-b['xy'])>=.065


def test_sphere_spawn_geometry_and_invalid_shape():
    import pybullet as p
    with TabletopScene() as scene:
        cube=scene.spawn_object('cube',(.1,0));sphere=scene.spawn_object('sphere',(.2,0),size=.04)
        assert cube!=sphere
        assert p.getCollisionShapeData(sphere,-1,physicsClientId=scene.client)[0][2]==p.GEOM_SPHERE
        assert p.getBasePositionAndOrientation(sphere,physicsClientId=scene.client)[0][2]==pytest.approx(.77)
        with pytest.raises(ValueError):scene.spawn_object('cone')
        with pytest.raises(ValueError):scene.spawn_object('sphere',(.6,0))
