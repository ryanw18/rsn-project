# Video → simulated IMU, compared with real IMU

Generate the accelerometer and gyroscope signals a body-worn IMU *would* record
from a video of an exercise performed with correct form, then compare that
reference signal with data from a real IMU.

```
video ──MediaPipe pose──▶ 3D landmarks ──segment kinematics──▶ simulated IMU ──reps + DTW + align──▶ metrics & plots
                                                                     ▲
                                                 real IMU CSV ───────┘
```

## Setup

```
pip install -r requirements.txt
```

The MediaPipe pose model (~10–30 MB) downloads to `models/` on first use.

## Quick start

```
# see where the sensor can be placed
python -m imu_sim placements

# ROS 2 bag (.mcap) from the IMU driver -> CSV
python mcap_to_csv.py ../FP-github/rsn-project/src/data/good_form_1 -o good_form_1.csv

# everything at once: video of correct form + real IMU recording
python -m imu_sim run lateral_raise.mp4 good_form_1.csv -p right_upper_arm --acc-unit m/s2 --gyr-unit rad/s -o results

# or: every recorded session against the reference video, then the report figures
python run_sessions.py        # -> report/runs/, report/*.csv
python report_figures.py      # -> report/figs/, report/table_*
```

### Comparison modes (`--mode`)

- **`reps` (default)**: rep by rep, independent of tempo. Use it when the
  reference video and the IMU recording were made **separately**, so the tempo,
  number of reps and pauses differ. Both recordings must **start at rest** in
  the exercise's start position.
- **`sync`**: one fixed time offset for the whole recording. Use it only when
  the video and the IMU were recorded **at the same time**. This validates the
  simulation itself.

`results/` then contains:

| file | contents |
|---|---|
| `pose_preview.mp4` | the video with the tracked skeleton drawn on it. **Check this first.** |
| `pose.npz` | raw landmarks (re-use it instead of the video to skip pose extraction) |
| `simulated_imu.csv` / `.png` | simulated IMU in the segment frame (m/s², rad/s) |
| **reps mode** | |
| `reps_timeline.png` | elevation from rest over time for both recordings, with the detected reps |
| `reps_overlay.png` | every rep on a 0–100 % time axis (shape) and on real time (tempo), against the template |
| `reps_channels.png` | template warped onto each IMU rep and rotated into the IMU's axes, per channel |
| `reps.csv` | one row per rep: peak, duration, raise / hold / lower time, peak speed, smoothness, shape error |
| `reps.json` | the same, plus the summary, mounting rotation and per-channel metrics |
| **sync mode** | |
| `aligned.csv` | simulated (rotated into the real sensor frame) and real signals on one time axis |
| `signals.png` | per-axis overlay of simulated vs real |
| `magnitude_sync.png` | \|acc\|, \|gyr\| and the time-sync correlation curve |
| `dtw.png` | dynamic-time-warping path and the warped signals |
| `metrics.json` | offset, mounting rotation, gyro bias, per-axis RMSE / NRMSE / Pearson r, DTW results |

### Step by step

```
python -m imu_sim extract  video.mp4 -o pose.npz --preview check.mp4 --model heavy
python -m imu_sim simulate pose.npz -p right_upper_arm --rate 100 --cutoff 6 -o sim.csv --plot
python -m imu_sim compare  sim.csv imu.csv -o comparison
```

### Real IMU CSV format

Columns are auto-detected (e.g. `time, ax, ay, az, gx, gy, gz`, `AccX (g)`,
`Gyroscope X`, `acc_x_ms2`…), and units are guessed: time in s/ms/µs/ns,
acceleration in g or m/s², rotation rate in deg/s or rad/s. The guesses are
printed. **Check them**, especially the gyro unit, and override any that are wrong:

```
--time-col Timestamp --acc-cols AccX AccY AccZ --gyr-cols GyrX GyrY GyrZ
--time-unit ms --acc-unit g --gyr-unit deg/s      (or --imu-rate 100 if there is no time column)
```

The accelerometer must be the **raw** accelerometer, including gravity, not "linear acceleration".

## How it works

**Pose.** MediaPipe Pose Landmarker returns 33 landmarks per frame in metres,
centred on the hips, with camera-aligned axes (+x right, +y down, +z away from
the camera).

**Root motion.** Hip-centred landmarks lose whole-body translation, such as the
squat descent or a jump. It is recovered from the hip's pixel trajectory scaled
to metres (`--no-root-motion` disables this). Motion toward or away from the
camera is not recovered.

**Segment frame.** A placement (see `imu_sim/skeleton.py`) defines the sensor's
x-axis along a segment (e.g. elbow→wrist) and a second landmark direction that
fixes the roll. Sensor orientation R(t) and position p(t) follow from these.

**Physics.** Landmarks are low-pass filtered (zero-phase Butterworth,
`--cutoff`), then
- accelerometer = Rᵀ (p̈ − g): specific force, so it reads +1 g "up" at rest
- gyroscope = body angular velocity, from Rᵀ Ṙ

Positions use a cubic spline and orientations a rotation spline, which also
resample the signal to `--rate`.

**Comparison, reps mode** (`imu_sim/reps.py`).
1. Elevation from rest: the angle between the sensor's "up" direction now and
   at rest, at the start of the recording. For the video this comes from the
   segment orientation; for the IMU it comes from the low-passed
   accelerometer. It does not depend on how the sensor is mounted, so nothing
   needs to be synced or aligned first. For a lateral raise it is the arm
   elevation.
2. Reps are found from the peaks of that angle. Reps below 60 % of the median
   peak are marked partial and left out of the summary.
3. The most typical video rep (the medoid by DTW distance) is the template.
4. Each IMU rep is time-warped onto the template (DTW), which removes tempo.
5. The mounting rotation is fitted on the warped pairs (Wahba on "up" vectors
   and gyro directions).
6. The table compares each rep's features with the template: peak elevation,
   duration, raise / hold / lower time, peak angular speed, speed peaks per
   rep (2 = one smooth raise and one smooth lower; more = choppy), tempo ratio
   and shape error (mean angle difference after time warping). Per-channel r
   after warping is reported too. Gyro and acceleration amplitudes scale with
   tempo, so judge form by the elevation features rather than gyro RMSE.

**Comparison, sync mode** (`imu_sim/compare.py`).
1. Both signals are resampled to a common rate, and the real IMU is low-pass
   filtered at the same cutoff, so the comparison is band-limited fairly.
2. Time offset: cross-correlation of \|gyr\| and \|acc\|. These do not depend
   on sensor orientation, so the sync works before the axes are known.
3. Mounting: the fixed rotation between segment axes and the real sensor axes
   is estimated by a Kabsch/Wahba fit on the gyroscope vectors, along with a
   constant gyro bias. The simulated signal is then expressed in the real
   sensor's axes.
4. Per-axis RMSE, NRMSE (RMSE ÷ real range) and Pearson r on the synced overlap.
5. DTW over all six channels, so a slower or faster tempo than the reference is
   not counted as a form error. Use `r (DTW)` and the DTW cost to judge
   movement *shape*. Use the warping path in `dtw.png` to see tempo
   differences (the diagonal means the same tempo).

## Recording tips (these matter more than any parameter)

- **Tripod, level camera, whole body in frame**, with the camera perpendicular
  to the main plane of motion (side view for squats and curls). If the camera
  is tilted, pass the true gravity direction with `--gravity`.
- **60 fps or more** if you can. Faster motion needs a higher frame rate and
  `--cutoff`, which must stay below fps/2.
- Good lighting, fitted clothing, and a plain background.
- **Sync event:** start each recording with 2–3 sharp taps or claps of the
  instrumented limb after standing still. This makes the offset estimate reliable.
- Same session (video and IMU recorded together) → the per-axis metrics
  validate the simulation itself. Different sessions (reference video vs a
  later attempt) → the DTW metrics are the ones to use for form comparison.
  Trim each recording to the exercise, or use `--max-lag`.

## Known limitations

- Monocular pose depth (z) is the least accurate axis, and MediaPipe's metric
  scale assumes average body proportions, so absolute accelerations can be
  off by roughly 10–20%. Correlation and DTW shape metrics are more robust
  than RMSE.
- Video-derived signals carry nothing above about 5–10 Hz: impacts and
  vibration will not match.
- Roll about a segment's long axis comes from nearby landmarks (the hand for
  the forearm) and is the noisiest gyro component. Lower `--cutoff` (3–4 Hz)
  if the gyro looks jittery. `upper_arm` roll is undefined when the elbow is straight.
- The mounting estimate needs rotation about more than one axis during the
  recording. For a single-plane movement, the rotation about the other axes
  is poorly determined. If the IMU was strapped with known axes, map them to
  the segment axes and use `--no-axis-align`.

## Tests

```
python tests/test_pipeline.py
```

These synthetic tests have known answers. They check the static gravity
reading and constant-rate spin with centripetal acceleration, compare
simulated curl gyro against analytic joint rates, and confirm the comparison
recovers a known time offset, mounting rotation, gyro bias and unit conversion.
