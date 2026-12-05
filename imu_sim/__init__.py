"""Simulate IMU data from video (pose estimation) and compare it with real IMU recordings."""
from .compare import CompareConfig, compare, summary_table
from .imu_io import load_imu_csv
from .pose import PoseSequence, extract_pose
from .reps import RepConfig, compare_reps, reps_table
from .skeleton import PLACEMENTS
from .virtual_imu import SimConfig, simulate_imu

__all__ = ["CompareConfig", "compare", "summary_table", "load_imu_csv", "PoseSequence",
           "extract_pose", "PLACEMENTS", "SimConfig", "simulate_imu",
           "RepConfig", "compare_reps", "reps_table"]
