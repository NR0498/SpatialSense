import numpy as np
import pybullet as p
import pytest
from control.sim.scene import Camera,TabletopScene
from control.sim.materials import apply_materials,render_material_rgbd


def test_cylinder_collision_dimensions_and_table_support():
    with TabletopScene() as scene:
        body=scene.spawn_object('cylinder',(.15,0),size=.04)
        lower,upper=p.getAABB(body,physicsClientId=scene.client)
        np.testing.assert_allclose(np.array(upper)-lower,[.04]*3,atol=.003)
        assert lower[2]==pytest.approx(.75,abs=.002)
        assert p.getCollisionShapeData(body,-1,physicsClientId=scene.client)[0][2]==p.GEOM_CYLINDER


def test_materials_change_appearance_without_changing_metric_depth_or_pose():
    with TabletopScene(Camera(width=160,height=120)) as scene:
        body=scene.spawn_cube();scene.step();rgb,depth=scene.render_rgbd()
        pose=p.getBasePositionAndOrientation(body,physicsClientId=scene.client)
        apply_materials(scene,body);styled,styled_depth=render_material_rgbd(scene)
        assert styled.shape==rgb.shape and styled.dtype==np.uint8
        assert np.mean(np.abs(styled.astype(float)-rgb))>1
        np.testing.assert_array_equal(depth,styled_depth)
        assert pose==p.getBasePositionAndOrientation(body,physicsClientId=scene.client)
