import cv2
import numpy as np
import pytest

from calibration.fiducial import marker_selection, resolve_dictionary, marker_length_m
from calibration.solve_handeye import transform
from control.sim.calibrate_handeye import detect_marker, marker_corners


@pytest.mark.parametrize('name',['TAG36H11','tag36h11','DICT_APRILTAG_36h11'])
def test_apriltag_family_aliases(name):
    canonical,dictionary=resolve_dictionary(name)
    assert canonical=='DICT_APRILTAG_36h11'
    assert dictionary.markerSize==6
    assert len(dictionary.bytesList)>3


def test_active_marker_and_explicit_legacy_override():
    name,marker_id,_=marker_selection()
    assert name=='DICT_APRILTAG_36h11' and marker_id==3
    name,marker_id,_=marker_selection('DICT_4X4_50',7)
    assert name=='DICT_4X4_50' and marker_id==7
    with pytest.raises(ValueError,match='Marker ID'):
        marker_selection('TAG36H11',9999)


def test_tag36h11_id3_detection_and_pnp_geometry():
    _,dictionary=resolve_dictionary('TAG36H11')
    size=.05  # Independent synthetic fixture size, not the physical marker measurement.
    matrix=np.array([[900.,0,400],[0,900.,300],[0,0,1.]])
    rotation=cv2.Rodrigues(np.array([np.pi-.3,.2,.1]))[0]
    truth=transform(rotation,[.03,.02,.6])
    projected=cv2.projectPoints(marker_corners(size),cv2.Rodrigues(rotation)[0],truth[:3,3],matrix,np.zeros(5))[0].reshape(4,2)
    marker=cv2.aruco.generateImageMarker(dictionary,3,400)
    warp=cv2.getPerspectiveTransform(np.array([[0,0],[399,0],[399,399],[0,399]],np.float32),projected.astype(np.float32))
    image=cv2.warpPerspective(marker,warp,(800,600),borderValue=255)
    result=detect_marker(cv2.cvtColor(image,cv2.COLOR_GRAY2RGB),dictionary,3,size,matrix)
    assert result is not None
    pose,_,error=result
    assert error<.5
    np.testing.assert_allclose(pose[:3,3],truth[:3,3],atol=.006)


def test_measured_scale_follows_only_active_identity():
    assert marker_length_m() == .053
    assert marker_length_m('TAG36H11', 3) == .053
    for family, identity in [('TAG36H11', 4), ('DICT_4X4_50', 7)]:
        with pytest.raises(ValueError, match='Different marker'):
            marker_length_m(family, identity)
        assert marker_length_m(family, identity, .06) == .06


@pytest.mark.parametrize('length', [0, -.053, .3, float('nan'), float('inf')])
def test_invalid_marker_scale_rejected(length):
    with pytest.raises(ValueError, match='finite'):
        marker_length_m(supplied_length=length)
