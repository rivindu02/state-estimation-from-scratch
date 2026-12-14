"""Replay one scenario in ROS 2 while all four filters run live on the same data.

Run it through ros/run.sh, or directly in a shell with ROS 2 sourced:
    python3 ros/replay.py --scenario symmetric --seed 1 --speed 2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import (Point, Pose, PoseArray, PoseStamped, PoseWithCovarianceStamped,
                               TransformStamped)
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from estimation import FILTERS  # noqa: E402
from estimation.sim import SCENARIOS, make_run  # noqa: E402

FRAME = "map"
SHOWN_PARTICLES = 1500


def to_pose(x):
    p = Pose()
    p.position.x, p.position.y = float(x[0]), float(x[1])
    p.orientation.z, p.orientation.w = float(np.sin(x[2] / 2)), float(np.cos(x[2] / 2))
    return p


class Replay(Node):
    def __init__(self, scenario, seed, speed, loop):
        super().__init__("state_estimation_replay")
        self.scenario, self.seed, self.loop = scenario, seed, loop
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_map = self.create_publisher(MarkerArray, "landmarks", latched)
        self.pub_info = self.create_publisher(MarkerArray, "info", 1)
        self.pub_truth = self.create_publisher(PoseStamped, "truth/pose", 10)
        self.pub_particles = self.create_publisher(PoseArray, "pf/particles", 1)
        self.pub_pose = {f: self.create_publisher(PoseWithCovarianceStamped, f"{f.lower()}/pose", 10)
                         for f in FILTERS}
        self.pub_path = {f: self.create_publisher(PathMsg, f"{f.lower()}/path", 1)
                         for f in ("truth", *FILTERS)}
        self.tf = TransformBroadcaster(self)
        self.start()
        self.timer = self.create_timer(self.run.world.dt / speed, self.step)

    def start(self):
        self.run, self.t = make_run(self.scenario, self.seed), 0
        self.rng = np.random.default_rng(self.seed)
        self.filters = {f: c(self.run.prior, self.run.world, np.random.default_rng(self.seed))
                        for f, c in FILTERS.items()}
        self.paths = {f: PathMsg() for f in self.pub_path}
        self.publish_landmarks()
        self.get_logger().info(f"{self.scenario}, seed {self.seed}: {SCENARIOS[self.scenario]}")

    def step(self):
        if self.t == len(self.run.odometry):
            if not self.loop:
                self.get_logger().info("finished")
                self.timer.cancel()
                return
            self.seed += 1
            self.start()
        reading = self.run.readings[self.t]
        for f in self.filters.values():
            f.predict(self.run.odometry[self.t])
            if reading is not None:
                f.update(*reading)
        self.t += 1
        self.publish()

    def header(self, msg):
        msg.header.frame_id = FRAME
        msg.header.stamp = self.get_clock().now().to_msg()
        return msg

    def publish(self):
        truth = self.run.truth[self.t]
        msg = self.header(PoseStamped())
        msg.pose = to_pose(truth)
        self.pub_truth.publish(msg)
        self.extend_path("truth", msg)
        tf = self.header(TransformStamped())
        tf.child_frame_id = "base_link"
        tf.transform.translation.x, tf.transform.translation.y = float(truth[0]), float(truth[1])
        tf.transform.rotation = msg.pose.orientation
        self.tf.sendTransform(tf)

        lines = [f"{self.scenario}   t = {self.t * self.run.world.dt:.1f} s"]
        for name, f in self.filters.items():
            x, P = f.estimate()
            out = self.header(PoseWithCovarianceStamped())
            out.pose.pose = to_pose(x)
            cov = np.zeros((6, 6))
            cov[np.ix_([0, 1, 5], [0, 1, 5])] = P  # ROS order: x, y, z, roll, pitch, yaw
            out.pose.covariance = cov.ravel().tolist()
            self.pub_pose[name].publish(out)
            stamped = PoseStamped(header=out.header, pose=out.pose.pose)
            self.extend_path(name, stamped)
            lines.append(f"{name} error {np.hypot(*(x[:2] - truth[:2])):.2f} m")

        pf = self.filters["PF"]
        lines[list(self.filters).index("PF") + 1] += f"  ({len(pf.X)} particles)"
        lines[list(self.filters).index("MHEKF") + 1] += f"  ({self.filters['MHEKF'].count} hypotheses)"
        cloud = self.header(PoseArray())
        pick = self.rng.choice(len(pf.X), min(SHOWN_PARTICLES, len(pf.X)), p=pf.w)
        cloud.poses = [to_pose(x) for x in pf.X[pick]]
        self.pub_particles.publish(cloud)
        self.publish_info("\n".join(lines))

    def extend_path(self, name, pose):
        path = self.paths[name]
        path.header = pose.header
        path.poses.append(pose)
        self.pub_path[name].publish(path)

    def marker(self, ns, kind, scale, rgba):
        m = self.header(Marker(ns=ns, type=kind, action=Marker.ADD))
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = scale
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        return m

    def publish_landmarks(self):
        m = self.marker("landmarks", Marker.CUBE_LIST, (0.4, 0.4, 0.4), (0.4, 0.4, 0.4, 1.0))
        m.points = [Point(x=float(x), y=float(y)) for x, y in self.run.world.landmarks]
        self.pub_map.publish(MarkerArray(markers=[m]))

    def publish_info(self, text):
        label = self.marker("text", Marker.TEXT_VIEW_FACING, (0.0, 0.0, 0.7), (0.1, 0.1, 0.1, 1.0))
        x0, x1, _, y1 = self.run.world.bounds
        label.pose.position.x, label.pose.position.y = (x0 + x1) / 2, y1 + 3.0
        label.text = text
        # Lines from the true robot to every landmark it hears right now.
        rays = self.marker("readings", Marker.LINE_LIST, (0.04, 0.0, 0.0), (0.4, 0.4, 0.4, 0.5))
        truth, lm = self.run.truth[self.t], self.run.world.landmarks
        seen = np.hypot(*(lm - truth[:2]).T) < self.run.world.sensor_range
        for x, y in lm[seen]:
            rays.points += [Point(x=float(truth[0]), y=float(truth[1])), Point(x=float(x), y=float(y))]
        if not rays.points:
            rays.action = Marker.DELETE
        self.pub_info.publish(MarkerArray(markers=[label, rays]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="symmetric")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time")
    ap.add_argument("--loop", action="store_true", help="start the next seed when a run ends")
    a = ap.parse_args()
    if a.speed <= 0:
        ap.error("--speed must be above 0")
    rclpy.init()
    node = Replay(a.scenario, a.seed, a.speed, a.loop)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise  # a real error; otherwise a publish raced with Ctrl-C shutdown
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
