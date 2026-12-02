#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID="${RESCUE_RVIZ_ROS_DOMAIN:-93}"

ros2 bag play rosbag --loop --delay 2 \
  --qos-profile-overrides-path playback_qos.yaml &
bag_pid=$!
trap 'kill -TERM "$bag_pid" 2>/dev/null || true; wait "$bag_pid" 2>/dev/null || true' EXIT
rviz2 -d run11.rviz
