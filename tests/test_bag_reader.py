import numpy as np
import pytest

pytest.importorskip("mcap_ros2")
from bag_reader import mcap_files, quat_to_euler


def test_identity_quaternion_is_zero_euler():
    yaw, pitch, roll = quat_to_euler(0.0, 0.0, 0.0, 1.0)
    assert (yaw, pitch, roll) == (0.0, 0.0, 0.0)


def test_pure_yaw_rotation():
    half = np.radians(90) / 2
    yaw, pitch, roll = quat_to_euler(0.0, 0.0, np.sin(half), np.cos(half))
    assert np.degrees(yaw) == pytest.approx(90)
    assert pitch == pytest.approx(0, abs=1e-12)
    assert roll == pytest.approx(0, abs=1e-12)


def test_pure_roll_rotation():
    half = np.radians(30) / 2
    yaw, pitch, roll = quat_to_euler(np.sin(half), 0.0, 0.0, np.cos(half))
    assert np.degrees(roll) == pytest.approx(30)


def test_mcap_files_sorts_split_files_numerically(tmp_path):
    for name in ["bag_10.mcap", "bag_2.mcap", "bag_1.mcap", "metadata.yaml"]:
        (tmp_path / name).touch()
    names = [f.split("/")[-1] for f in mcap_files(str(tmp_path))]
    assert names == ["bag_1.mcap", "bag_2.mcap", "bag_10.mcap"]


def test_mcap_files_single_file_passthrough(tmp_path):
    f = tmp_path / "one.mcap"
    f.touch()
    assert mcap_files(str(f)) == [str(f)]


def test_mcap_files_empty_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        mcap_files(str(tmp_path))
