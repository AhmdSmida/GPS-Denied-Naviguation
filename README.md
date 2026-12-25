# GPS-Denied Autonomous Forest Person-Tracking Drone

![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros)
![PX4 SITL v1.15.4](https://img.shields.io/badge/PX4-SITL%20v1.15.4-0B7285)
![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-F59F00)
![YOLOv11n](https://img.shields.io/badge/YOLOv11n-CUDA%20ONNX-76B900?logo=nvidia)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

## Project Overview

A reproducible, **100% GPS-denied** autonomous quadrotor simulation built on **Ubuntu 24.04 / WSL2**, autonomously tracking a walking person through a dense forest.

<p align="center">
  <img src="https://github.com/user-attachments/assets/f4825b54-f28a-4fb0-9951-fc4f9d778982" alt="Autonomous Forest Tracking Showcase" width="540" />
</p>

## Table of Contents

- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Core Components](#core-components)
- [Sampling Frequencies](#sampling-frequencies)
- [Coordinate Frames](#coordinate-frames)
- [Sensor Fusion](#sensor-fusion)
- [Automated Configuration](#automated-configuration)
- [Kalman Filter Algorithm Implementation](#kalman-filter-algorithm-implementation)
- [Live Inspection with Foxglove Studio](#live-inspection-with-foxglove-studio)
- [Demo Video](#demo-video)
- [Prerequisites](#prerequisites)
- [Setup & Running Guide](#setup--running-guide)
- [Reflection & Evolution to v1](#reflection--evolution-to-v1)
- [Known Limitations & v2 Roadmap](#known-limitations--v2-roadmap)
- [License](#license)

---

## System Architecture

The software is organized as a modular **ROS 2 Jazzy** system that separates the simulator, perception, tracking, path planning, and flight control. All ROS 2 modules share one standard coordinate convention (`East-North-Up`). A Gazebo bridge (`ros_gz_bridge`) handles sensor and gimbal messages with the simulator, while a single flight controller bridge (`px4_interface_node`, connected via `MicroXRCEAgent`) converts coordinates and commands to and from PX4's format.

<p align="center">
  <img src="https://github.com/user-attachments/assets/98f7834d-3d33-43e9-86dc-00d22fbdc5b3" alt="System Architecture" width="900" />
</p>

---

## Repository Structure

```text
.
├── configs/
│   ├── foxglove_layout.json        # Prebuilt Foxglove Studio dashboard layout
│   ├── mission.yaml                # Central mission, perception, tracker & planner config
│   ├── px4_gps_denied.params       # Declarative PX4 EKF2 GPS-denied parameters
│   ├── rtabmap_icp.yaml            # 3D LiDAR Frame-to-Map ICP configuration
│   └── test_environment.yaml       # Test Environment forest & actor definition
├── scripts/
│   ├── bootstrap_wsl.sh            # Idempotent Linux/WSL2 ext4 setup (venv, DDS, PX4, px4_msgs)
│   ├── export_models.py            # YOLOv11n ONNX FP32/FP16 export & CUDA benchmark
│   ├── build_x500_forest_model.py  # x500_forest SDF model generator
│   └── generate_assets_and_world.py# Procedural PBR meshes/textures, hiker DAEs, SDF world
├── src/
│   ├── forest_vio_bridge/          # ENU/FLU <-> NED/FRD transforms + px4_interface_node
│   ├── forest_perception/          # CUDA YOLOv11n + ByteTrack + torso depth + HSV Re-ID
│   ├── forest_target_tracker/      # 6-state 3D EKF + Breadcrumbs + 2-axis gimbal stabilizer
│   ├── forest_lattice_planner/     # Rolling 3D voxel EDF + 54-primitive LOS lattice planner
│   └── forest_sim_bringup/         # Launch file, x500_forest SDF, model:// assets & worlds
└── Makefile                        # One-command workflow targets
```

---

## Core Components

| Module (`src/`) | Role |
|---|---|
| **`forest_sim_bringup`** | Starts the simulation world, drone model, sensors, and all software modules together; also drives the spectator chase camera. |
| **`forest_vio_bridge`** | Combines LiDAR position matching, downward distance sensor height, and motion sensors to estimate the drone's pose without GPS, and translates commands to and from PX4. |
| **`forest_perception`** | Detects people in camera images using YOLOv11n on the GPU, assigns track IDs across frames, measures distance to the torso, and extracts clothing color signatures. |
| **`forest_target_tracker`** | Keeps lock on the chosen person (using motion prediction and color matching when temporarily hidden behind trees) and levels the camera gimbal during flight. |
| **`forest_lattice_planner`** | Builds a live 3D obstacle map around the drone, evaluates candidate flight paths to avoid trees while keeping the person in view, and sends safe velocity commands. |

---

## Sampling Frequencies

- **Flight bridge & target follower:** run at **50 times per second (50 Hz)** for smooth stabilization and gimbal leveling.
- **Local path planner:** updates at **20 times per second (20 Hz)** to react quickly to nearby trees and moving turns.
- **Downward distance sensor:** updates at **40 times per second (40 Hz)** to hold steady height above uneven ground.
- **3D LiDAR scanner:** scans at **15 times per second (15 Hz)** for mapping and GPS-denied localization.

---

## Coordinate Frames

ROS 2 and Gazebo use standard **robotics** conventions (with `+Z` pointing **Up**), while PX4 uses **aerospace** conventions (with `+Z` pointing **Down**). The flight controller bridge (`px4_interface_node`) converts between these two frames so the drone moves in the right directions:

| Frame | Convention | Axes | Conversion from ROS 2 |
|---|---|---|---|
| **World (ROS 2 & Gazebo)** | `ENU` | `+X` East, `+Y` North, `+Z` Up *(quaternion `[x, y, z, w]`)* | Reference frame |
| **Body (ROS 2)** | `FLU` | `+X` Forward, `+Y` Left, `+Z` Up | Reference frame |
| **World (PX4)** | `NED` | `+X` North, `+Y` East, `+Z` Down | Swap `X` & `Y`, flip `Z` |
| **Body (PX4)** | `FRD` | `+X` Forward, `+Y` Right, `+Z` Down | Keep `X`, flip `Y` & `Z` |

---

## Sensor Fusion

Because GPS is disabled, **`px4_interface_node`** combines three onboard sources to build a single, complete 3D pose (`/odom/fused`) and publish `odom → base_link` at **50 Hz**:

- **Horizontal position & heading (`X, Y, yaw`) from `icp_odometry`:** Matches 3D LiDAR scans to estimate how far the drone moved and which direction it faces. We set `publish_tf: false` so `icp_odometry` does not fight with `px4_interface_node` over `odom → base_link`.
- **Height above ground (`Z`) from the downward distance sensor:** The sensor is mounted `0.06 m` below the drone's center. When the drone tilts, the beam hits the ground at an angle and reads longer than the true vertical height, so we project it straight down using the drone's roll and pitch:

  $$z_{\text{tof}} = 0.06 + \text{range} \times \cos(\text{roll}) \times \cos(\text{pitch})$$

- **Tilt (`roll, pitch`) from the IMU:** Gives the drone's real orientation relative to gravity.

---

## Automated Configuration

All simulation and flight parameters are automated before running the simulation instead of being hardcoded or edited inside third-party repositories:

- **Mission & Autonomy Config (`configs/mission.yaml`):** Centralizes mission speeds, takeoff altitude, perception thresholds, tracker settings, and planner limits.
- **LiDAR Odometry Config (`configs/rtabmap_icp.yaml`):** Configures 3D LiDAR scan-to-map ICP parameters (`VoxelSize`, `ScanMaxSize`, `publish_tf: false`).
- **Non-Invasive PX4 Setup (`configs/px4_gps_denied.params`):** At every launch, `mission.launch.py` automatically writes a `px4-rc.params` startup script into the external runtime folder (`~/forest_runtime`) and prepends that folder to `PATH`. PX4 reads and applies those GPS-denied parameters before `ekf2` starts, keeping the `PX4-Autopilot` repository completely clean and unmodified.

---

## Kalman Filter Algorithm Implementation

The system runs **two independent Extended Kalman Filters**: one to estimate the motion of the tracked person, and one to estimate the state of the drone without GPS.

### 1. Target Estimator

- **Prediction step (motion model):** Propagates the person's 3D state using a constant-velocity model. This step relies purely on mathematics and does not read the camera:

  $$\text{new pos} = \text{old pos} + \text{velocity} \times dt$$

- **Update step (sensor measurement):** Corrects the prediction using noisy 3D positions extracted from RGB-D camera detections.
- **Purpose:** Smooths frame-to-frame depth and bounding-box jitter, infers the person's 3D velocity (`vx, vy, vz`) from position history, and coasts cleanly on predicted motion when the person is temporarily occluded behind a tree.

### 2. Drone State Estimator

- **Prediction step (inertial model):** Integrates onboard IMU acceleration and angular velocity measurements at high rate.
- **Update step (GPS-denied aiding):** Replaces GPS with live **3D LiDAR scan-to-map ICP** (`icp_odometry`) for horizontal position and heading (`XY`, `yaw`), and a **downward ToF distance sensor** for height above ground (`Z`).
- **Operation in unknown environments:** The drone constructs a local reference map incrementally as it flies. The primary remaining challenges in unseen environments are **cumulative drift** over long distances and **featureless areas** where LiDAR has sparse geometry to match.

---

## Live Inspection with Foxglove Studio

The project ships with a prebuilt **Foxglove Studio dashboard** (`configs/foxglove_layout.json`) so you can watch the drone's internal perception, mapping, planning, and live telemetry graphs in real time while the simulation runs. `make sim` launches `foxglove_bridge` automatically on port **`8765`**.

### Dashboard Panels

| Panel | What It Shows | Topics |
|---|---|---|
| **3D Forest View** | Live 3D point cloud, occupied obstacle voxels, candidate and selected flight paths, fused and ICP drone poses, EKF target estimate, occlusion breadcrumbs, and ground-truth reference marker | `/lidar/points`, `/planner/voxel_cloud`, `/planner/primitives`, `/planner/selected_path`, `/odom/fused`, `/icp_odom`, `/target/ekf_pose`, `/target/breadcrumbs`, `/gt/target_pose` |
| **Chase Camera** | Always-on 3rd-person view anchored behind the drone facing the tracked person | `/cinema/image_raw` |
| **Onboard Gimbal HUD** | Stabilized onboard camera view with bounding boxes, track IDs, and status overlay | `/hud/image_raw` |
| **Standoff & Clearance Plot** | Distance to the tracked person vs. clearance from the nearest tree | `/diagnostics/standoff_m`, `/diagnostics/min_tree_clearance_m` |
| **Tracking vs GT & AGL Plot** | Live drone X position, EKF target estimate, ground-truth target X, and height above ground | `/odom/fused`, `/target/ekf_pose`, `/gt/target_pose`, `/px4/agl_m` |
| **Latency & FPS Plot** | Live YOLOv11n inference time and perception throughput | `/diagnostics/latency_ms`, `/diagnostics/fps` |

---

## Demo Video

The full demo video ([Watch on YouTube](https://youtu.be/pwOzqr4lxTs)) is captured from **one continuous, uninterrupted autonomous flight** in the `test_environment` map and follows all the phases of the mission:

<p align="center">
  <a href="https://youtu.be/pwOzqr4lxTs">
    <img src="https://img.youtube.com/vi/pwOzqr4lxTs/hqdefault.jpg" alt="Watch Demo Video on YouTube" width="640" />
  </a>
</p>

1. **Phase 0:** Takeoff & target lock
2. **Phase 1:** High-speed S-curve pursuit
3. **Phase 2:** Symmetric twin-tree pine & birch gates
4. **Phase 3:** Distractor crossover
5. **Phase 4:** Wide-oak occlusion + sharp 90° turn
6. **Phase 5:** High-speed sprint finish

---

## Prerequisites

### System Requirements

| Component | Recommended |
|---|---|
| **OS** | Ubuntu 24.04 LTS (native or Windows 11 WSL2 with WSLg) |
| **CPU** | 6+ cores |
| **RAM** | 16 GB+ (`12 GB` allocated if using WSL2) |
| **GPU** | NVIDIA GPU with CUDA support, 4 GB VRAM *(actual usage ~0.5 GB)* |
| **Storage** | 20 GB+ free on Linux `ext4` (for `~/forest_runtime`) |

---

## Setup & Running Guide

Follow these steps from a fresh Ubuntu 24.04 (or Windows 11 WSL2) terminal to go from cloning the repository to running the full GPS-denied simulation. Heavy runtime artifacts (`PX4-Autopilot`, `Micro-XRCE-DDS-Agent`, Python `venv`, and build outputs) are placed on native Linux `ext4` under `${FOREST_RUNTIME_DIR:-$HOME/forest_runtime}` for fast I/O.

### 1. Clone the Repository

```bash
git clone https://github.com/AhmdSmida/GPS-Denied-Naviguation.git
cd GPS-Denied-Naviguation
```

### 2. Install System & ROS 2 Jazzy Packages

```bash
sudo apt update && sudo apt install -y \
  ros-jazzy-desktop ros-jazzy-ros-gz ros-jazzy-rtabmap-odom \
  ros-jazzy-foxglove-bridge ros-jazzy-rosbag2-storage-mcap \
  git cmake ninja-build python3-venv python3-colcon-common-extensions ffmpeg
```
*(If building PX4 SITL for the first time, also install PX4's Ubuntu dependencies via `PX4-Autopilot/Tools/setup/ubuntu.sh --no-nuttx`.)*

### 3. Run the One-Time Bootstrap

Sets up `~/forest_runtime`, creates the Python virtual environment (PyTorch/CUDA, ONNX Runtime GPU, OpenCV, Ultralytics), and clones/builds `Micro-XRCE-DDS-Agent`, `PX4-Autopilot` v1.15.4, and `px4_msgs`.

```bash
make bootstrap
```

### 4. Export the YOLOv11n Model

Exports the YOLOv11n ONNX model into `~/forest_runtime/models/` and benchmarks CUDA latency.

```bash
make export-model
```

### 5. Generate the Forest World & Assets

Generates PBR tree/terrain meshes and textures, downloads and re-textures the walking hiker models, and builds `test_environment.sdf`.

```bash
make worlds
```

### 6. Build the ROS 2 Packages

Compiles all 5 packages in `src/` with `--symlink-install` into `~/forest_runtime/ws_install`.

```bash
make build
```

### 7. Launch the Simulation

```bash
# With Gazebo GUI window:
make sim

# Headless (lower CPU/GPU usage):
make sim HEADLESS=true
```

Wait about 15 to 20 seconds for Gazebo, PX4 SITL, and the autonomy nodes to finish starting. The drone will automatically verify GPS-denied mode, arm, take off, lock onto the walking person, and begin tracking.

### 8. Open the Foxglove Dashboard (Optional)

While `make sim` is running (`foxglove_bridge` listens automatically on port **`8765`**):
1. Open **Foxglove Studio** (desktop app or [app.foxglove.dev](https://app.foxglove.dev)).
2. Click **Open connection → Foxglove WebSocket** and connect to:
   ```text
   ws://localhost:8765
   ```
3. Go to **Layout → Import from file** and select `configs/foxglove_layout.json`.

### 9. Stop the Simulation Cleanly

Press **`Ctrl+C`** in the terminal running `make sim`. If any background processes stay open, stop them with:

```bash
pkill -9 -f "MicroXRCEAgent|gz sim|px4_sitl_default|ros_gz_bridge|icp_odometry|perception_node|target_tracker_node|lattice_planner_node|world_helper_node|px4_interface_node|foxglove_bridge" 2>/dev/null || true
```

---

## Reflection & Evolution to v1

Key issues encountered in the first attempt and the changes that shaped **v1**:

| Subsystem | First Approach | Design in This Stack | Why It Matters & Where First Approach Fell Short |
|---|---|---|---|
| **Architecture & Launch** | Docker + Windows MATLAB R2024b over a TCP bridge (4 terminals + MATLAB) | Native Linux/WSL2 ROS 2 Jazzy stack with `make sim` | Removed Docker/Windows networking lags, CR/LF hangs, and manual multi-tab startup. |
| **Localization** | Manual `pxh>` commands (left `EKF2_GPS_CTRL=7` enabled) + 2D LiDAR | Automated `px4-rc.params` (`EKF2_GPS_CTRL=0`) + 3D LiDAR ICP + downward ToF | First approach was not truly GPS-denied and a flat 2D scan tilted into the ground when pitching. |
| **Perception** | CPU-bound PyTorch YOLOv11n inside Docker (`5 to 10 FPS`) | CUDA ONNX YOLOv11n + ByteTrack + HSV Re-ID | First approach lagged badly and risked swapping IDs when people crossed paths. |
| **Camera & Depth** | Fixed camera + bounding-box height fallback for actors | 50 Hz 2-axis stabilized gimbal + actor torso depth proxies | First approach lost sight of the person during drone pitch and missed actors in the depth buffer. |
| **Obstacle Avoidance** | 2D Artificial Potential Fields (APF) in MATLAB | Live 3D voxel map + 54-primitive lattice planner | APF gets stuck between symmetric trees; the 3D lattice threads gates and flanks occlusions. |

---

## Known Limitations & v2 Roadmap

- **Scripted actor trajectories (v1):** Actor paths in `configs/test_environment.yaml` are deterministic waypoint scripts for reproducible benchmarking. **v2** will evaluate generalization on randomized, unseen actor trajectories and procedurally varied forest layouts.
- **Pure scan-to-map ICP drift:** Without loop closure, long flights accumulate `~1–2 m` lateral drift vs. world coordinates; **v2** will evaluate ground-truth UAV clearance directly alongside pose-graph / loop-closure SLAM.
- **Photorealistic simulation backend:** The ROS 2 autonomy stack is simulator-agnostic; **v2** targets a higher-VRAM GPU (e.g., RTX 3060 12 GB) for real-time `1.0×` high-density PBR or NVIDIA Isaac Sim / Pegasus integration.

---

## License

Released under the [MIT License](LICENSE).
