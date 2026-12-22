"""Launcher path isolation and refusal to move on mismatched calibration."""
import subprocess
import sys

import pytest

from scripts import teleoperate_so101 as launcher


def test_command_paths_do_not_depend_on_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    command = launcher.teleop_command(30, .5)
    assert f'--robot.calibration_dir={launcher.ROOT / "calibration/lerobot/so_follower"}' in command
    assert f'--teleop.calibration_dir={launcher.ROOT / "calibration/lerobot/so_leader"}' in command
    assert '--robot.id=so101_follower' in command


@pytest.mark.parametrize('follower_ok,leader_ok', [(False, True), (True, False)])
def test_mismatch_blocks_motion(follower_ok, leader_ok, monkeypatch):
    from control.robot import calibration_audit
    monkeypatch.setattr(sys, 'argv', ['teleoperate_so101', '--run'])
    monkeypatch.setattr(calibration_audit, 'audit', lambda profile: dict(
        lerobot_is_calibrated=follower_ok, calibration_file='fixture', differences={}))
    monkeypatch.setattr(launcher, 'check_leader', lambda: dict(matches=leader_ok))
    monkeypatch.setattr(launcher.os, 'execv', lambda *args: pytest.fail('Mismatch must never launch motion'))
    with pytest.raises(SystemExit) as error:
        launcher.main()
    assert error.value.code == 2


def test_direct_file_help_from_another_directory(tmp_path):
    result = subprocess.run([sys.executable, str(launcher.ROOT / 'scripts/teleoperate_so101.py'), '--help'],
                            cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert '--run' in result.stdout
