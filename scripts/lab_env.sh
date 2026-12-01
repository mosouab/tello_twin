#!/usr/bin/env bash
# Source this file inside the jazzy container before real lab flights (spec section 2.2):
#   source scripts/lab_env.sh [ROS_DOMAIN_ID] [FASTDDS_PROFILE_PATH] [STATIC_PEER_IP]
#
# Keeps DDS on the lab Ethernet interface (whitelisted in fastdds_lab.xml) and off the Tello Wi-Fi link.

_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${1:-${ROS_DOMAIN_ID:-0}}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="SUBNET"
export FASTRTPS_DEFAULT_PROFILES_FILE="${2:-$_REPO_ROOT/src/tello_bringup/config/fastdds_lab.xml}"
if [ -n "${3:-}" ]; then
  export ROS_STATIC_PEERS="$3"
fi
echo "lab_env: ROS_DOMAIN_ID=$ROS_DOMAIN_ID RANGE=$ROS_AUTOMATIC_DISCOVERY_RANGE PROFILE=$FASTRTPS_DEFAULT_PROFILES_FILE"
