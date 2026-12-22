"""Derive compound convex jaw collisions; never edit the official vendored robot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'control/sim/so101_urdf'
OUTPUT = ROOT / 'control/sim/assets/gripper-collision'
PARTS = ('wrist_roll_follower_so101_v1', 'moving_jaw_so101_v1')
PARAMETERS = dict(resolution=500000, depth=20, concavity=.001,
                  planeDownsampling=4, convexhullDownsampling=4,
                  maxNumVerticesPerCH=64, minVolumePerCH=.0001)


def stl_triangles(path):
    data = Path(path).read_bytes()
    count = struct.unpack_from('<I', data, 80)[0]
    if len(data) != 84 + count * 50:
        raise ValueError('Expected binary STL')
    dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    return np.frombuffer(data, dtype=dtype, offset=84)['vertices'].astype(float)


def build(output=OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(parameters=PARAMETERS, pybullet_api_version=p.getAPIVersion(),
                    scope='Derived collision-only convex decomposition of official jaw meshes; original visuals/inertia/joints preserved.',
                    sources={}, outputs={})
    for name in PARTS:
        source = VENDOR / 'assets' / (name + '.stl')
        tri = stl_triangles(source)
        vertices, indices = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
        obj = output / (name + '-input.obj')
        with obj.open('w') as stream:
            stream.write('# Converted from official RobotStudio STL in meters. See LICENSE.\n')
            for v in vertices:
                stream.write('v %.9g %.9g %.9g\n' % tuple(v))
            for face in indices.reshape(-1, 3) + 1:
                stream.write('f %d %d %d\n' % tuple(face))
        dest = output / (name + '.obj')
        p.vhacd(str(obj), str(dest), str(output / (name + '.log')), **PARAMETERS)
        if not dest.is_file():
            raise RuntimeError('VHACD did not create output')
        hulls = sum(line.startswith('o ') for line in dest.read_text().splitlines())
        if hulls < 2:
            raise RuntimeError('Expected multiple convex parts, not another single hull')
        manifest['sources'][name] = dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(), triangles=len(tri))
        manifest['outputs'][name] = dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), hulls=hulls)
    tree = ET.parse(VENDOR / 'so101_new_calib.urdf')
    for mesh in tree.findall('.//mesh'):
        source = VENDOR / mesh.get('filename')
        # Every visual stays official. Only these two collision elements change.
        mesh.set('filename', os.path.relpath(source.resolve(), output.resolve()))
    for coll in tree.findall('.//collision'):
        mesh = coll.find('geometry/mesh')
        if mesh is not None and Path(mesh.get('filename')).stem in PARTS:
            mesh.set('filename', Path(mesh.get('filename')).stem + '.obj')
    tree.write(output / 'so101_compound_jaws.urdf', encoding='utf-8', xml_declaration=True)
    (output / 'LICENSE').write_bytes((VENDOR / 'LICENSE').read_bytes())
    manifest['urdf_source_sha256'] = hashlib.sha256((VENDOR / 'so101_new_calib.urdf').read_bytes()).hexdigest()
    manifest['generator_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest['derived_urdf_sha256'] = hashlib.sha256((output / 'so101_compound_jaws.urdf').read_bytes()).hexdigest()
    (output / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return output / 'so101_compound_jaws.urdf'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(build(args.output))
