import numpy as np
import pytest
from perception.box_sanity import BoxSanityConfig, check_box_sanity
from perception import localize

K = dict(fx=500., fy=500., cx=320., cy=240.)
CONFIG = BoxSanityConfig(expected_size_m=.035)


def test_image_area_rejected_without_depth():
    r = check_box_sanity([0,0,640,480], (480,640), K, CONFIG)
    assert r['reason'] == 'image_area_exceeded'
    assert r['status'] == 'rejected'


def test_projected_size_depends_on_depth_and_intrinsics():
    depth = np.full((480,640), 1.)
    assert check_box_sanity([100,100,125,125], depth.shape, K, CONFIG, depth)['status'] == 'accepted'
    # 60px box is <10% of image, but >6x expected 17.5px-square frontal area.
    assert check_box_sanity([100,100,160,160], depth.shape, K, CONFIG, depth)['reason'] == 'projected_area_exceeded'
    assert check_box_sanity([100,100,160,160], depth.shape, K, CONFIG, depth/2)['status'] == 'accepted'
    k2=dict(K,fx=1000,fy=1000)
    assert check_box_sanity([100,100,160,160], depth.shape, k2, CONFIG, depth)['status'] == 'accepted'


@pytest.mark.parametrize('depth,reason', [(None,'aligned_depth_required'),
    (np.full((480,640),np.nan),'insufficient_box_depth'),
    (np.zeros((480,640)), 'insufficient_box_depth')])
def test_missing_depth_never_silently_passes(depth,reason):
    r=check_box_sanity([100,100,125,125],(480,640),K,CONFIG,depth)
    assert r['status']=='review_required'
    assert r['reason']==reason


def test_partial_invalid_depth_and_area_only():
    depth=np.full((480,640),1.);depth[100:114,100:125]=np.inf
    assert check_box_sanity([100,100,125,125],depth.shape,K,CONFIG,depth)['status']=='review_required'
    assert check_box_sanity([100,100,125,125],depth.shape,K,BoxSanityConfig())['reason']=='image_area_only'


@pytest.mark.parametrize('box,depth,status', [([0,0,640,480],None,'detection_rejected'),
    ([100,100,125,125],None,'detection_review_required'),
    ([100,100,160,160],np.ones((480,640)),'detection_rejected')])
def test_gate_precedes_sam_depth_and_xyz(monkeypatch,box,depth,status):
    monkeypatch.setattr(localize,'detect_objects',lambda *a:[dict(confidence=.99,box_xyxy=box)])
    def forbidden(*a,**kw):raise AssertionError('Downstream inference/geometry must not run')
    for name in ('segment_object','get_depth','backproject'):
        monkeypatch.setattr(localize,name,forbidden)
    r=localize.locate_object(np.zeros((480,640,3),np.uint8),'cube',intrinsics=K,
        external_depth_map=depth,box_sanity=CONFIG)
    assert r['status']==status
    assert r['position_camera_m'] is None
    assert r['confidence']==.99


@pytest.mark.parametrize('kwargs',[{'expected_size_m':0},{'max_image_area_fraction':1.5},
    {'max_projected_area_ratio':np.nan},{'min_depth_coverage':0},{'min_depth_samples':0}])
def test_invalid_policy(kwargs):
    with pytest.raises(ValueError):BoxSanityConfig(**kwargs)
