"""The gyro offset has to be expressed in the SLAM trajectory reference before colorization uses it."""
import numpy as np
import pytest

from raven_app import workflow
from raven_app.workflow import auto_sync_imu_gyro, gyro_dt_in_slam_reference, imu_clock_origin

IMU_START = 1_796_965_053.381320       # first IMU header stamp of a real Raven bag
SLAM_START = IMU_START + 0.34182       # its first FAST-LIVO2 pose


def _rate(t):
    """A burst pattern the cross-correlation can lock onto (rad/s, t in seconds)."""
    return np.radians(60.0 * np.maximum(0.0, np.sin(1.3 * t)) ** 2
                      + 25.0 * np.maximum(0.0, np.sin(0.37 * t + 1.0)) ** 4)


def _imu_bag(path, start, seconds, rate_hz=200.0, topic='/imu'):
    rosbag1 = pytest.importorskip('rosbags.rosbag1')
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS1_NOETIC)
    T = store.types
    with rosbag1.Writer(path) as writer:
        conn = writer.add_connection(topic, 'sensor_msgs/msg/Imu', typestore=store)
        for k in range(int(seconds * rate_hz)):
            t = start + k / rate_hz
            sec = int(t)
            nsec = int(round((t - sec) * 1e9))
            if nsec >= 1_000_000_000:
                sec, nsec = sec + 1, nsec - 1_000_000_000
            msg = T['sensor_msgs/msg/Imu'](
                header=T['std_msgs/msg/Header'](seq=k, stamp=T['builtin_interfaces/msg/Time'](sec=sec, nanosec=nsec),
                                                frame_id='imu'),
                orientation=T['geometry_msgs/msg/Quaternion'](x=0.0, y=0.0, z=0.0, w=1.0),
                orientation_covariance=np.zeros(9),
                angular_velocity=T['geometry_msgs/msg/Vector3'](x=0.0, y=0.0, z=float(_rate(t - start))),
                angular_velocity_covariance=np.zeros(9),
                linear_acceleration=T['geometry_msgs/msg/Vector3'](x=0.0, y=0.0, z=9.81),
                linear_acceleration_covariance=np.zeros(9),
            )
            writer.write(conn, int(round(t * 1e9)), store.serialize_ros1(msg, conn.msgtype))
    return path


def test_conversion_maps_an_event_to_the_same_instant():
    event = IMU_START + 12.0          # absolute LiDAR clock
    t_video = 45.0                    # the same event on the camera's timeline
    gyro_dt = t_video - (event - IMU_START)
    dt = gyro_dt_in_slam_reference(gyro_dt, IMU_START, SLAM_START)
    assert SLAM_START + (t_video - dt) == pytest.approx(event, abs=1e-6)
    assert dt - gyro_dt == pytest.approx(0.34182, abs=1e-6)


def test_first_imu_stamp_is_the_sync_origin(tmp_path, monkeypatch):
    bag = _imu_bag(tmp_path / 'raven.bag', IMU_START, 40.0)
    assert imu_clock_origin(bag, '/imu') == pytest.approx(IMU_START, abs=1e-6)

    # The camera started 7.25 s before the bag; its gyro sees the same bursts.
    lead = 7.25
    cam_t = np.arange(0.0, 46.0, 0.005)
    monkeypatch.setattr(workflow, 'extract_insv_gyro', lambda _path: (cam_t, _rate(cam_t - lead)))
    gyro_dt = auto_sync_imu_gyro(bag, tmp_path / 'clip.insv', imu_topic='/imu')
    assert gyro_dt == pytest.approx(lead, abs=0.02)

    dt = gyro_dt_in_slam_reference(gyro_dt, imu_clock_origin(bag, '/imu'), SLAM_START)
    event_video_time = lead + 12.0
    assert SLAM_START + (event_video_time - dt) == pytest.approx(IMU_START + 12.0, abs=0.02)
