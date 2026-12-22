"""Decode the actual generated target and check physical page geometry."""
import json
import re

import cv2
import numpy as np
from PIL import Image
import pytest

from calibration.make_marker import make_marker


def test_generated_printable_marker_decodes_and_keeps_size_unmeasured(tmp_path):
    folder=tmp_path/'marker'
    metadata=make_marker(folder)
    image=cv2.imread(str(folder/'marker-card.png'),cv2.IMREAD_GRAYSCALE)
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners,ids,_=detector.detectMarkers(image)
    assert ids.ravel().tolist()==[7]
    assert image.shape==(800,800)
    np.testing.assert_allclose(corners[0].reshape(4,2),[[100,100],[699,100],[699,699],[100,699]],atol=1)
    png=Image.open(folder/'marker-card.png')
    assert png.info['dpi'][0]==pytest.approx(254,abs=.01)
    pdf=(folder/'marker-a4.pdf').read_bytes()
    match=re.search(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]',pdf)
    assert match
    np.testing.assert_allclose([float(v)*25.4/72 for v in match.groups()],[210,297],atol=.01)
    assert metadata['measured_black_square_edge_m'] is None
    assert json.loads((folder/'marker.json').read_text())['dictionary']=='DICT_4X4_50'
    assert 'width="210mm" height="297mm"' in (folder/'marker-a4.svg').read_text()
    with pytest.raises(FileExistsError):
        make_marker(folder)


def test_bad_marker_id_is_rejected_before_writing(tmp_path):
    with pytest.raises(ValueError,match='Marker ID'):
        make_marker(tmp_path/'bad',marker_id=50)
    assert not (tmp_path/'bad').exists()
