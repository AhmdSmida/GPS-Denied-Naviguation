#!/usr/bin/env bash
set -euo pipefail

# Idempotent native WSL2 setup for the GPS-Denied Forest Drone Tracking Simulation.
# Keeps all heavy build artifacts, venv, PX4, and DDS agent on ext4 ($HOME/forest_runtime).

RUNTIME_DIR="${FOREST_RUNTIME_DIR:-$HOME/forest_runtime}"
WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${RUNTIME_DIR}/venv"

echo "[1/5] Preparing ext4 runtime directory at ${RUNTIME_DIR}..."
mkdir -p "${RUNTIME_DIR}/models" "${RUNTIME_DIR}/ws/src" "${RUNTIME_DIR}/logs"

echo "[2/5] Creating Python venv at ${VENV_DIR}..."
if [ ! -d "${VENV_DIR}" ]; then
  python3 -m venv "${VENV_DIR}" --system-site-packages
fi
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel setuptools
# Pin numpy<2 for compatibility with ROS 2 Jazzy cv_bridge
pip install --upgrade "numpy<2" \
  "onnx>=1.16,<1.18" \
  onnxruntime-gpu \
  nvidia-cuda-runtime-cu12 \
  nvidia-cublas-cu12 \
  nvidia-cudnn-cu12 \
  nvidia-cufft-cu12 \
  nvidia-curand-cu12 \
  ultralytics \
  lapx \
  numba \
  scipy \
  matplotlib \
  pyyaml \
  mcap \
  mcap-ros2-support \
  pytest \
  opencv-python

# Ensure ROS 2 Jazzy is sourced safely (never install OSRF gz-harmonic!)
echo "[3/5] Building Micro-XRCE-DDS-Agent v2.4.3..."
set +u
source /opt/ros/jazzy/setup.bash
set -u

if [ ! -d "${RUNTIME_DIR}/Micro-XRCE-DDS-Agent" ]; then
  git clone --branch v2.4.3 --depth 1 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git "${RUNTIME_DIR}/Micro-XRCE-DDS-Agent"
fi
if [ ! -f "${RUNTIME_DIR}/install/bin/MicroXRCEAgent" ]; then
  mkdir -p "${RUNTIME_DIR}/Micro-XRCE-DDS-Agent/build"
  cd "${RUNTIME_DIR}/Micro-XRCE-DDS-Agent/build"
  cmake .. -G Ninja \
    -DCMAKE_INSTALL_PREFIX="${RUNTIME_DIR}/install" \
    -DUAGENT_USE_SYSTEM_FASTDDS=ON \
    -DUAGENT_USE_SYSTEM_FASTCDR=ON \
    -DUAGENT_BUILD_EXECUTABLE=ON
  ninja -j"$(nproc)"
  ninja install
fi

echo "[4/5] Cloning and building PX4-Autopilot v1.15.4 + px4_msgs release/1.15..."
if [ ! -d "${RUNTIME_DIR}/PX4-Autopilot" ]; then
  git clone --branch v1.15.4 --depth 1 --recursive https://github.com/PX4/PX4-Autopilot.git "${RUNTIME_DIR}/PX4-Autopilot"
fi
if [ ! -d "${RUNTIME_DIR}/px4_msgs" ]; then
  git clone --branch release/1.15 --depth 1 https://github.com/PX4/px4_msgs.git "${RUNTIME_DIR}/px4_msgs"
fi

# Build px4_msgs on ext4
ln -sfn "${RUNTIME_DIR}/px4_msgs" "${RUNTIME_DIR}/ws/src/px4_msgs"
cd "${RUNTIME_DIR}/ws"
colcon build --packages-select px4_msgs \
  --build-base "${RUNTIME_DIR}/ws_build" \
  --install-base "${RUNTIME_DIR}/ws_install" \
  --event-handlers console_cohesion+

# Build PX4 SITL with Jazzy's vendored Gazebo Harmonic on PATH/CMAKE_PREFIX_PATH
cd "${RUNTIME_DIR}/PX4-Autopilot"
if [ ! -f "${RUNTIME_DIR}/PX4-Autopilot/build/px4_sitl_default/bin/px4" ]; then
  DONT_RUN=1 make px4_sitl_default
fi

echo "[5/5] Exporting and verifying YOLO11n ONNX on CUDA..."
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
python3 "${WORKSPACE_DIR}/scripts/export_models.py" --benchmark

echo "BOOTSTRAP_COMPLETE"
