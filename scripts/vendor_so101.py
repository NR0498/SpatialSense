"""Vendor the official SO-101 follower and referenced meshes; no packages installed."""
import hashlib
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

COMMIT = "a758567c3978dfeefe282ede0500085a48fe8f78"
BASE = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{COMMIT}/"
DEST = Path(__file__).resolve().parents[1] / "control/sim/so101_urdf"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}

    def fetch(remote, local):
        data = urllib.request.urlopen(BASE + remote, timeout=60).read()
        path = DEST / local
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[local] = {"source": BASE + remote, "sha256": hashlib.sha256(data).hexdigest()}
        return data

    urdf = fetch("Simulation/SO101/so101_new_calib.urdf", "so101_new_calib.urdf")
    for name in sorted({m.attrib['filename'] for m in ET.fromstring(urdf).iter('mesh')}):
        if name.startswith('/') or '..' in Path(name).parts or '://' in name:
            raise ValueError(f"Unexpected mesh path: {name}")
        fetch("Simulation/SO101/" + name, name)
    fetch("LICENSE", "LICENSE")
    (DEST / "provenance.json").write_text(json.dumps({"repository": "https://github.com/TheRobotStudio/SO-ARM100", "commit": COMMIT, "files": files}, indent=2) + "\n")
    print(f"Vendored {len(files)} files into {DEST}")


if __name__ == '__main__':
    main()
