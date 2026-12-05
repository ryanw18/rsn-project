"""Convert a ROS 2 rosbag (.mcap) of IMUmsg messages to a CSV for imu_sim.

    python mcap_to_csv.py BAG [-o OUT.csv] [--topic /imu]

BAG is either a rosbag2 folder (containing *.mcap and metadata.yaml) or a
single .mcap file. The message definitions are embedded in the .mcap, so ROS
does not need to be installed.

Output columns: time (s, from 0), acc_x/y/z (m/s^2), gyr_x/y/z (rad/s),
mag_x/y/z (tesla). The VectorNav driver publishes the sensor's raw values,
which are already in these units.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from mcap_ros2.reader import read_ros2_messages


def mcap_files(path: Path) -> list[Path]:
    if path.is_dir():
        files = sorted(path.glob("*.mcap"))
        if not files:
            raise FileNotFoundError(
                f"No .mcap files in {path} (metadata.yaml alone has no data)")
        return files
    if not path.exists():
        raise FileNotFoundError(path)
    return [path]


def read_imu_bag(path: str | Path, topic: str = "/imu") -> pd.DataFrame:
    rows = []
    for f in mcap_files(Path(path)):
        for item in read_ros2_messages(str(f), topics=[topic]):
            m = item.ros_msg
            st = m.header.stamp
            t = st.sec * 1_000_000_000 + st.nanosec  # integer ns, no float rounding
            if t == 0:  # unstamped message: fall back to the bag's record time
                t = item.log_time_ns
            a, g, b = m.imu.linear_acceleration, m.imu.angular_velocity, m.mag_field.magnetic_field
            rows.append((t, a.x, a.y, a.z, g.x, g.y, g.z, b.x, b.y, b.z))
    if not rows:
        raise ValueError(f"No messages on topic {topic} in {path}")
    df = pd.DataFrame(rows, columns=["time", "acc_x", "acc_y", "acc_z",
                                     "gyr_x", "gyr_y", "gyr_z", "mag_x", "mag_y", "mag_z"])
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    df["time"] = (df["time"] - df["time"].iloc[0]) * 1e-9
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", help="rosbag2 folder or .mcap file")
    ap.add_argument("-o", "--out", help="output CSV (default: <bag name>.csv next to the bag)")
    ap.add_argument("--topic", default="/imu")
    args = ap.parse_args(argv)

    bag = Path(args.bag)
    df = read_imu_bag(bag, args.topic)
    out = Path(args.out) if args.out else bag.with_name(bag.stem + ".csv")
    df.to_csv(out, index=False)
    dur = df["time"].iloc[-1]
    print(f"saved {out}: {len(df)} samples, {dur:.1f} s, ~{(len(df) - 1) / dur:.1f} Hz")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
