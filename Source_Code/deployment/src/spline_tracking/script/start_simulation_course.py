#!/usr/bin/env python3
"""Stand at the fresh Gazebo spawn, then yield AUTO velocity to the tracker."""
import math
import time

import rospy
from doggy_msgs.msg import DoggyMove
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float32MultiArray, String


def main():
    rospy.init_node("start_simulation_course")
    if not rospy.get_param("/use_sim_time", False):
        raise RuntimeError("This entry point requires Gazebo simulation time")
    rospy.wait_for_service("/gazebo/get_model_state", timeout=120)
    state = {"pose": None, "input": 0, "output": 0, "controller": None, "complete": None}

    def on_pose(msg):
        state["pose"] = msg.pose.pose.position

    def on_input(msg):
        if len(msg.data) == 31 and all(math.isfinite(x) for x in msg.data):
            state["input"] += 1

    def on_output(msg):
        if len(msg.data) == 12 and all(math.isfinite(x) for x in msg.data):
            state["output"] += 1

    def on_controller(msg):
        state["controller"] = msg.data

    def on_complete(msg):
        state["complete"] = msg.data

    subscriptions = [
        rospy.Subscriber("/ground_truth/state", Odometry, on_pose, queue_size=1),
        rospy.Subscriber("/rl_input_vector", Float32MultiArray, on_input, queue_size=1),
        rospy.Subscriber("/rl_output", Float32MultiArray, on_output, queue_size=1),
        rospy.Subscriber("/net_controller_node/controller_state", String, on_controller, queue_size=1),
        rospy.Subscriber("/spline_tracking/route_complete", Bool, on_complete, queue_size=1),
    ]
    mode_pub = rospy.Publisher("/doggy_cmd", DoggyMove, queue_size=1)
    zero_pub = None

    def wait_until(predicate, description, tick=None):
        start = time.monotonic()
        while not rospy.is_shutdown():
            if predicate():
                return
            if time.monotonic() - start > 120:
                raise RuntimeError("Timed out waiting for " + description)
            if tick is not None:
                tick()
            time.sleep(0.025)
        raise rospy.ROSInterruptException("Simulation stopped during " + description)

    try:
        wait_until(lambda: rospy.Time.now().to_sec() > 0 and state["pose"] is not None
                   and state["input"] > 5 and state["output"] > 5
                   and state["controller"] == "PASSIVE" and state["complete"] is False
                   and mode_pub.get_num_connections() > 0, "fresh simulation and inference")
        pose = state["pose"]
        if not all(math.isfinite(x) for x in (pose.x, pose.y, pose.z)) or math.hypot(pose.x - 6.0, pose.y - 4.5) > 0.5:
            raise RuntimeError("Start a fresh simulation at the released spawn (6, 4.5)")
        command = DoggyMove()
        command.ctrl_mode = DoggyMove.CTRL_MODE_RL
        command.gait_code = 3  # A
        command.cmd_code = DoggyMove.CMD_STAND_UP
        zero_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)

        def stand():
            mode_pub.publish(command)
            zero_pub.publish(Twist())

        stand_start = rospy.Time.now().to_sec()
        rospy.loginfo("Simulation demo: standing in A for four simulation seconds")
        wait_until(lambda: rospy.Time.now().to_sec() - stand_start >= 4.0, "stand-up", stand)
        if state["controller"] != "LOCOMOTION:3":
            raise RuntimeError("A did not become active during stand-up")
        # No competing cmd_vel publisher remains when AUTO starts.
        zero_pub.unregister()
        zero_pub = None
        time.sleep(0.1)
        command.ctrl_mode = DoggyMove.CTRL_MODE_AUTO
        for _ in range(20):
            if rospy.is_shutdown():
                return
            mode_pub.publish(command)
            time.sleep(0.025)
        rospy.loginfo("Simulation demo: AUTO selected; tracker owns velocity and stops at the endpoint")
    finally:
        if zero_pub is not None:
            zero_pub.unregister()
        mode_pub.unregister()
        for subscription in subscriptions:
            subscription.unregister()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, rospy.ROSException) as error:
        rospy.logerr("Simulation demo did not start: %s", error)
        raise SystemExit(1)
