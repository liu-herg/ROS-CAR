#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

MODE="${1:-camera}"
if [[ $# -gt 0 ]]; then
  shift
fi

MODEL1_PATH="${MODEL1_PATH:-/home/nvidia/data-shunt/models/yolov8n_fp16.engine}"
MODEL2_PATH="${MODEL2_PATH:-/home/nvidia/data-shunt/models/yolov8n_2_fp16.engine}"
THRESHOLD="${THRESHOLD:-0.50}"
STAGE2_THRESHOLD="${STAGE2_THRESHOLD:-}"
CANDIDATE_THRESHOLD="${CANDIDATE_THRESHOLD:-0.001}"
CLOUD_URL="${CLOUD_URL:-}"
CLOUD_TIMEOUT="${CLOUD_TIMEOUT:-10.0}"
TOP_K="${TOP_K:-5}"
CAMERA_INPUT="${CAMERA_INPUT:-csi://0}"
CAPTURE_WIDTH="${CAPTURE_WIDTH:-1920}"
CAPTURE_HEIGHT="${CAPTURE_HEIGHT:-1080}"
DISPLAY_WIDTH="${DISPLAY_WIDTH:-960}"
DISPLAY_HEIGHT="${DISPLAY_HEIGHT:-540}"
CAMERA_FPS="${CAMERA_FPS:-30}"
CAMERA_FLIP="${CAMERA_FLIP:-0}"
CAMERA_PIPELINE="${CAMERA_PIPELINE:-}"
DISPLAY_OUTPUT="${DISPLAY_OUTPUT:-display://0}"
IMAGE_TOPIC="${IMAGE_TOPIC:-/camera/image_raw}"
RESULT_TOPIC="${RESULT_TOPIC:-/data_shunt/result}"
FRAME_SKIP="${FRAME_SKIP:-0}"
PRINT_JSON="${PRINT_JSON:-1}"
CONTROL="${CONTROL:-0}"
WAIT_ENTER="${WAIT_ENTER:-0}"
PREVIEW="${PREVIEW:-1}"
WARMUP_FRAMES="${WARMUP_FRAMES:-5}"
AUTO_SAVE="${AUTO_SAVE:-1}"
PICTURE_DIR="${PICTURE_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
SAVE_FRAME="${SAVE_FRAME:-}"
SAVE_ANNOTATED="${SAVE_ANNOTATED:-}"
SAVE_JSON="${SAVE_JSON:-}"

usage() {
  cat <<EOF
Usage:
  $0 camera      Run CSI camera + display inference directly. This is the default.
  $0 once        Wait for one capture, run inference once, save one annotated image, then exit.
  $0 repeat      Keep capturing: press Enter/Space/C once for each inference, Q/Esc to stop.
  $0 camera-test Test the OpenCV GStreamer camera pipeline without loading YOLO.
  $0 roslaunch   Run the ROS1 launch file.
  $0 rosnode     Run the ROS1 Python node directly.

Common environment variables:
  MODEL1_PATH=/home/nvidia/data-shunt/models/yolov8n_fp16.engine
  MODEL2_PATH=/home/nvidia/data-shunt/models/yolov8n_2_fp16.engine
  THRESHOLD=0.50
  STAGE2_THRESHOLD=
  CANDIDATE_THRESHOLD=0.001
  CLOUD_URL=
  CLOUD_TIMEOUT=10.0
  TOP_K=5
  CAMERA_INPUT=csi://0
  CAPTURE_WIDTH=1920
  CAPTURE_HEIGHT=1080
  DISPLAY_WIDTH=960
  DISPLAY_HEIGHT=540
  CAMERA_FPS=30
  CAMERA_FLIP=0
  CAMERA_PIPELINE=
  DISPLAY_OUTPUT=display://0
  PRINT_JSON=1
  CONTROL=0
  WAIT_ENTER=0
  PREVIEW=1
  WARMUP_FRAMES=5
  AUTO_SAVE=1
  PICTURE_DIR=
  OUTPUT_DIR=
  SAVE_FRAME=
  SAVE_ANNOTATED=
  SAVE_JSON=

ROS environment variables:
  IMAGE_TOPIC=/camera/image_raw
  RESULT_TOPIC=/data_shunt/result
  FRAME_SKIP=0
  ROS_SETUP=~/catkin_ws/devel/setup.bash

Examples:
  $0
  CONTROL=1 $0 camera
  CAMERA_INPUT=/dev/video0 $0 camera
  CAMERA_INPUT=/dev/video0 $0 once
  ROS_SETUP=~/catkin_ws/devel/setup.bash $0 roslaunch
EOF
}

build_camera_args() {
  local args=(
    "${SCRIPT_DIR}/jetson_inference_shunt.py"
    --model1 "${MODEL1_PATH}"
    --model2 "${MODEL2_PATH}"
    --threshold "${THRESHOLD}"
    --candidate-threshold "${CANDIDATE_THRESHOLD}"
    --top-k "${TOP_K}"
    --input "${CAMERA_INPUT}"
    --output "${DISPLAY_OUTPUT}"
    --capture-width "${CAPTURE_WIDTH}"
    --capture-height "${CAPTURE_HEIGHT}"
    --display-width "${DISPLAY_WIDTH}"
    --display-height "${DISPLAY_HEIGHT}"
    --camera-fps "${CAMERA_FPS}"
    --camera-flip "${CAMERA_FLIP}"
  )

  if [[ -n "${STAGE2_THRESHOLD}" ]]; then
    args+=(--stage2-threshold "${STAGE2_THRESHOLD}")
  fi
  if [[ -n "${CLOUD_URL}" ]]; then
    args+=(--cloud-url "${CLOUD_URL}")
  fi
  args+=(--cloud-timeout "${CLOUD_TIMEOUT}")
  if [[ -n "${CAMERA_PIPELINE}" ]]; then
    args+=(--camera-pipeline "${CAMERA_PIPELINE}")
  fi
  if [[ "${PRINT_JSON}" == "1" || "${PRINT_JSON}" == "true" ]]; then
    args+=(--print-json)
  fi
  if [[ "${CONTROL}" == "1" || "${CONTROL}" == "true" ]]; then
    args+=(--control)
  fi

  printf '%s\n' "${args[@]}"
}

run_camera() {
  local args=()
  while IFS= read -r item; do
    args+=("${item}")
  done < <(build_camera_args)

  exec python3 "${args[@]}" "$@"
}

run_once() {
  local args=()
  while IFS= read -r item; do
    args+=("${item}")
  done < <(build_camera_args)

  args+=(--once --warmup-frames "${WARMUP_FRAMES}")
  if [[ "${WAIT_ENTER}" == "1" || "${WAIT_ENTER}" == "true" ]]; then
    args+=(--wait-enter)
  fi
  if [[ "${PREVIEW}" == "1" || "${PREVIEW}" == "true" ]]; then
    args+=(--preview)
  fi
  if [[ "${AUTO_SAVE}" == "1" || "${AUTO_SAVE}" == "true" ]]; then
    args+=(--auto-save)
  fi
  if [[ -n "${PICTURE_DIR}" ]]; then
    args+=(--picture-dir "${PICTURE_DIR}")
  fi
  if [[ -n "${OUTPUT_DIR}" ]]; then
    args+=(--output-dir "${OUTPUT_DIR}")
  fi
  if [[ -n "${SAVE_FRAME}" ]]; then
    args+=(--save-frame "${SAVE_FRAME}")
  fi
  if [[ -n "${SAVE_ANNOTATED}" ]]; then
    args+=(--save-annotated "${SAVE_ANNOTATED}")
  fi
  if [[ -n "${SAVE_JSON}" ]]; then
    args+=(--save-json "${SAVE_JSON}")
  fi

  exec python3 "${args[@]}" "$@"
}

run_repeat() {
  local args=()
  while IFS= read -r item; do
    args+=("${item}")
  done < <(build_camera_args)

  args+=(--once --repeat --warmup-frames "${WARMUP_FRAMES}")
  if [[ "${PREVIEW}" == "1" || "${PREVIEW}" == "true" ]]; then
    args+=(--preview)
  fi
  if [[ "${AUTO_SAVE}" == "1" || "${AUTO_SAVE}" == "true" ]]; then
    args+=(--auto-save)
  fi
  if [[ -n "${PICTURE_DIR}" ]]; then
    args+=(--picture-dir "${PICTURE_DIR}")
  fi
  if [[ -n "${OUTPUT_DIR}" ]]; then
    args+=(--output-dir "${OUTPUT_DIR}")
  fi

  exec python3 "${args[@]}" "$@"
}

run_camera_test() {
  local args=()
  while IFS= read -r item; do
    args+=("${item}")
  done < <(build_camera_args)

  args+=(--camera-test)
  exec python3 "${args[@]}" "$@"
}

source_ros_setup() {
  local setup_file="${ROS_SETUP:-${HOME}/catkin_ws/devel/setup.bash}"
  if [[ -f "${setup_file}" ]]; then
    # shellcheck source=/dev/null
    source "${setup_file}"
  fi
}

run_roslaunch() {
  source_ros_setup
  exec roslaunch data_shunt_ros jetson_data_shunt_ros1.launch \
    image_topic:="${IMAGE_TOPIC}" \
    result_topic:="${RESULT_TOPIC}" \
    model1_path:="${MODEL1_PATH}" \
    model2_path:="${MODEL2_PATH}" \
    threshold:="${THRESHOLD}" \
    cloud_url:="${CLOUD_URL}" \
    cloud_timeout:="${CLOUD_TIMEOUT}" \
    frame_skip:="${FRAME_SKIP}" \
    top_k:="${TOP_K}" \
    "$@"
}

run_rosnode() {
  source_ros_setup
  export ROS_NAMESPACE="${ROS_NAMESPACE:-}"
  exec python3 "${SCRIPT_DIR}/ros1_jetson_shunt_node.py" "$@"
}

case "${MODE}" in
  camera)
    run_camera "$@"
    ;;
  once)
    run_once "$@"
    ;;
  repeat)
    run_repeat "$@"
    ;;
  camera-test)
    run_camera_test "$@"
    ;;
  roslaunch)
    run_roslaunch "$@"
    ;;
  rosnode)
    run_rosnode "$@"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    echo "Unknown mode: ${MODE}" >&2
    usage >&2
    exit 2
    ;;
esac
