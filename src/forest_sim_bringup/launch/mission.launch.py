"""Master One-Command ROS 2 Launch for GPS-Denied Forest Person-Tracking Drone Simulation.

Usage:
  ros2 launch forest_sim_bringup mission.launch.py scenario:=test_environment headless:=false
"""

import glob
import os
from pathlib import Path
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _runtime_dir() -> Path:
    """Return the native Linux runtime directory holding PX4, DDS agent, and venv."""
    return Path(os.environ.get("FOREST_RUNTIME_DIR", str(Path.home() / "forest_runtime")))


def _find_venv_site_packages(runtime_dir: Path) -> str:
    """Locate the Python virtual environment's site-packages path under ``runtime_dir``."""
    matches = sorted(glob.glob(str(runtime_dir / "venv" / "lib" / "python*" / "site-packages")))
    return matches[0] if matches else ""


def _cuda_ld_library_path(runtime_dir: Path, venv_sp: str) -> str:
    """Build LD_LIBRARY_PATH including WSL CUDA libs, DDS agent libs, and pip NVIDIA wheels."""
    dirs = ["/usr/lib/wsl/lib", str(runtime_dir / "install" / "lib")]
    if venv_sp:
        dirs.extend(sorted(glob.glob(str(Path(venv_sp) / "nvidia" / "*" / "lib"))))
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    if cur:
        dirs.append(cur)
    return ":".join(d for d in dirs if d)


def _venv_pythonpath(venv_sp: str) -> str:
    cur = os.environ.get("PYTHONPATH", "")
    if not venv_sp:
        return cur
    return f"{venv_sp}:{cur}" if cur else venv_sp


def _resolve_repo_root() -> Path:
    """Locate the workspace root containing configs/mission.yaml."""
    env_root = os.environ.get("FOREST_WS_DIR")
    if env_root and (Path(env_root) / "configs" / "mission.yaml").exists():
        return Path(env_root)
    # Works whether launched from source tree or via --symlink-install
    here = Path(__file__).resolve()
    for parent in [here] + list(here.parents):
        if (parent / "configs" / "mission.yaml").exists():
            return parent
    return Path(get_package_share_directory("forest_sim_bringup"))


def _load_mission_cfg(repo_root: Path) -> dict:
    cfg_path = repo_root / "configs" / "mission.yaml"
    if cfg_path.exists():
        return yaml.safe_load(cfg_path.read_text()) or {}
    return {}


def _launch_setup(context, *args, **kwargs):
    """Resolve launch arguments and construct all Gazebo, PX4, bridge, and ROS 2 actions."""
    scenario = LaunchConfiguration("scenario").perform(context)
    headless = LaunchConfiguration("headless").perform(context).lower() == "true"
    record_mcap = LaunchConfiguration("record_mcap").perform(context).lower() == "true"
    auto_arm = LaunchConfiguration("auto_arm").perform(context).lower() == "true"
    foxglove = LaunchConfiguration("foxglove").perform(context).lower() == "true"

    repo_root = _resolve_repo_root()
    runtime_dir = _runtime_dir()
    venv_sp = _find_venv_site_packages(runtime_dir)
    mcfg = _load_mission_cfg(repo_root)

    sim_cfg = mcfg.get("simulation", {})
    perc_cfg = mcfg.get("perception", {})
    gimbal_cfg = mcfg.get("gimbal", {})
    reid_cfg = mcfg.get("reid", {})
    tgt_cfg = mcfg.get("target_tracker", {})
    plan_cfg = mcfg.get("planner", {})

    px4_dir = runtime_dir / "PX4-Autopilot"
    world_sdf = repo_root / "src" / "forest_sim_bringup" / "worlds" / f"{scenario}.sdf"
    meta_json = repo_root / "src" / "forest_sim_bringup" / "worlds" / f"{scenario}_meta.json"
    icp_cfg = repo_root / "configs" / "rtabmap_icp.yaml"
    px4_params = repo_root / "configs" / "px4_gps_denied.params"

    gz_resource_path = f"{repo_root}/src/forest_sim_bringup/models:{px4_dir}/Tools/simulation/gz/models"
    gz_flags = "-r -s" if headless else "-r"
    cuda_ld = _cuda_ld_library_path(runtime_dir, venv_sp)

    model_meta = str(perc_cfg.get("model_meta_path", "")).strip()
    if not model_meta:
        model_meta = str(runtime_dir / "models" / "active_model.json")

    is_wsl = Path("/proc/version").exists() and "microsoft" in Path("/proc/version").read_text(errors="ignore").lower()
    actions = []
    if is_wsl:
        # Ensure WSLg D3D12 NVIDIA GPU acceleration for ogre2 on WSL2
        actions.extend([
            SetEnvironmentVariable("GALLIUM_DRIVER", "d3d12"),
            SetEnvironmentVariable("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA"),
        ])
    actions.extend([
        SetEnvironmentVariable("LD_LIBRARY_PATH", cuda_ld),
        SetEnvironmentVariable("PYTHONPATH", _venv_pythonpath(venv_sp)),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", gz_resource_path),
        SetEnvironmentVariable("PX4_SYS_AUTOSTART", "4001"),
        SetEnvironmentVariable("PX4_GZ_STANDALONE", "1"),
        SetEnvironmentVariable("PX4_GZ_MODEL_NAME", "x500_forest"),
        SetEnvironmentVariable("PX4_GZ_WORLD", scenario),
    ])

    # 1. Clean stale FastDDS shared memory & launch Micro XRCE-DDS Agent
    actions.append(
        ExecuteProcess(
            cmd=[
                "bash", "-c",
                f"rm -f /dev/shm/fastrtps* /dev/shm/rtps* ; "
                f"export LD_LIBRARY_PATH='{runtime_dir}/install/lib':\"$LD_LIBRARY_PATH\" ; "
                f"exec '{runtime_dir}/install/bin/MicroXRCEAgent' udp4 -p 8888",
            ],
            output="screen",
            name="micro_xrce_agent",
        )
    )

    # 2. Gazebo Harmonic (ogre2 PBR)
    actions.append(
        ExecuteProcess(
            cmd=[
                "bash", "-c",
                f"export LD_LIBRARY_PATH=/usr/lib/wsl/lib:\"$LD_LIBRARY_PATH\"; "
                f"exec gz sim {gz_flags} '{world_sdf}'",
            ],
            output="screen",
            name="gazebo_harmonic",
        )
    )

    # 3. PX4 SITL with declarative GPS-denied startup params placed in rootfs (keeps PX4 git clean!)
    #    rcS line 14 searches PATH before ${R}etc/init.d-posix and line 232 runs `. px4-rc.params`.
    px4_bin = px4_dir / "build" / "px4_sitl_default" / "bin" / "px4"
    px4_rootfs = px4_dir / "build" / "px4_sitl_default" / "rootfs"
    px4_romfs = px4_dir / "ROMFS" / "px4fmu_common"
    params_rc = px4_rootfs / "px4-rc.params"
    imu_topic = f"/world/{scenario}/model/x500_forest/link/base_link/sensor/imu_sensor/imu"
    px4_cmd = (
        f"echo '[px4_wait] Waiting for Gazebo /clock and x500_forest IMU...'; "
        f"for i in $(seq 1 60); do "
        f"  if timeout 3 gz topic -e -t '{imu_topic}' -n 1 >/dev/null 2>&1 && "
        f"     timeout 3 gz topic -e -t /clock -n 1 >/dev/null 2>&1; then "
        f"    echo \"[px4_wait] Gazebo sensors & /clock live after attempt $i\"; break; "
        f"  fi; "
        f"  sleep 1.0; "
        f"done; "
        f"sleep 1.5 && "
        f"mkdir -p '{px4_rootfs}' && "
        f"rm -f '{px4_rootfs}'/parameters* '{px4_rootfs}'/eeprom/parameters* && "
        f"{{ echo '#!/bin/sh'; awk 'NF==2 && $1 !~ /^#/ {{print \"param set \" $1 \" \" $2}}' '{px4_params}'; }} > '{params_rc}' && "
        f"chmod +x '{params_rc}' && "
        f"cd '{px4_rootfs}' && "
        f"export PATH='{px4_rootfs}':\"$PATH\" && "
        f"exec '{px4_bin}' -d '{px4_romfs}' -s etc/init.d-posix/rcS -w '{px4_rootfs}'"
    )
    actions.append(
        ExecuteProcess(
            cmd=["bash", "-c", px4_cmd],
            output="screen",
            name="px4_sitl",
        )
    )

    # 4. ROS-Gazebo sensor, clock, gimbal, cinema camera, and SetEntityPose service bridge
    bridge_args = [
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        "/rgbd/image@sensor_msgs/msg/Image[gz.msgs.Image",
        "/rgbd/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
        "/rgbd/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        "/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked",
        "/rangefinder/range@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
        "/x500_forest/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
        "/x500_forest/gimbal/cmd_roll@std_msgs/msg/Float64]gz.msgs.Double",
        "/x500_forest/gimbal/cmd_pitch@std_msgs/msg/Float64]gz.msgs.Double",
        "/cinema/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
        "/cinema/uav_gt_odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        f"/world/{scenario}/set_pose@ros_gz_interfaces/srv/SetEntityPose@gz.msgs.Pose@gz.msgs.Boolean",
    ]
    actions.append(
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="ros_gz_bridge",
            arguments=bridge_args,
            output="screen",
            parameters=[{"use_sim_time": True}],
        )
    )

    # 5. World helper (actor torso proxy sync, cinema chase cam, dynamic gimbal TF, GT eval topics)
    actions.append(
        Node(
            package="forest_sim_bringup",
            executable="world_helper_node",
            name="world_helper_node",
            output="screen",
            parameters=[
                {
                    "use_sim_time": True,
                    "meta_json_path": str(meta_json),
                    "world_name": scenario,
                    "enable_cinema_cam": True,
                }
            ],
        )
    )

    # 6. 3D LiDAR-Inertial ICP Odometry (Frame-to-Map local submap; publish_tf=false -> fused node owns TF)
    actions.append(
        Node(
            package="rtabmap_odom",
            executable="icp_odometry",
            name="icp_odometry",
            output="screen",
            parameters=[str(icp_cfg), {"use_sim_time": True}],
            remappings=[
                ("scan_cloud", "/lidar/points"),
                ("imu", "/imu/data"),
                ("odom", "/icp_odom"),
            ],
        )
    )

    # 7. PX4 ENU<->NED Interface Node (50 Hz ToF+IMU+ICP fusion, odom->base_link TF, EV injection, flight FSM)
    actions.append(
        Node(
            package="forest_vio_bridge",
            executable="px4_interface_node",
            name="px4_interface_node",
            output="screen",
            parameters=[
                {
                    "use_sim_time": True,
                    "auto_arm_takeoff": auto_arm,
                    "takeoff_alt_m": float(sim_cfg.get("flight_altitude_agl_m", 1.85)),
                    "min_alt_agl_m": float(sim_cfg.get("min_altitude_agl_m", 1.30)),
                    "max_alt_agl_m": float(sim_cfg.get("max_altitude_agl_m", 2.60)),
                }
            ],
        )
    )

    # 8. CUDA ONNX YOLOv11n + ByteTrack + 3D Torso Depth Perception
    actions.append(
        Node(
            package="forest_perception",
            executable="perception_node",
            name="perception_node",
            output="screen",
            parameters=[
                {
                    "use_sim_time": True,
                    "model_meta_path": model_meta,
                    "allow_cpu_fallback": bool(perc_cfg.get("allow_cpu_fallback", False)),
                    "conf_threshold": float(perc_cfg.get("conf_threshold", 0.18)),
                    "nms_iou_threshold": float(perc_cfg.get("nms_iou_threshold", 0.45)),
                    "sync_slop_sec": float(perc_cfg.get("sync_slop_sec", 0.03)),
                    "nominal_person_height_m": float(perc_cfg.get("nominal_person_height_m", 1.72)),
                }
            ],
        )
    )

    # 9. 6-State 3D EKF + Breadcrumb Queue + Appearance/Mahalanobis Re-ID + 50 Hz 2-Axis Gimbal
    actions.append(
        Node(
            package="forest_target_tracker",
            executable="target_tracker_node",
            name="target_tracker_node",
            output="screen",
            parameters=[
                {
                    "use_sim_time": True,
                    "coasting_enter_sec": float(tgt_cfg.get("coasting_enter_sec", 0.25)),
                    "searching_enter_sec": float(tgt_cfg.get("searching_enter_sec", 6.0)),
                    "failsafe_enter_sec": float(tgt_cfg.get("failsafe_enter_sec", 12.0)),
                    "gimbal_default_pitch_rad": float(gimbal_cfg.get("default_pitch_rad", -0.18)),
                    "gimbal_pitch_min_rad": float(gimbal_cfg.get("pitch_min_rad", -1.18)),
                    "gimbal_pitch_max_rad": float(gimbal_cfg.get("pitch_max_rad", 0.38)),
                    "gimbal_roll_limit_rad": float(gimbal_cfg.get("roll_max_rad", 0.55)),
                    "kp_yaw_visual": float(tgt_cfg.get("kp_yaw_visual", 1.45)),
                    "max_yaw_rate_rad_s": float(tgt_cfg.get("max_yaw_rate_rad_s", 1.05)),
                    "min_appearance_sim_locked": float(reid_cfg.get("min_appearance_sim_locked", 0.48)),
                    "min_appearance_sim_reacq": float(reid_cfg.get("min_appearance_sim_reacq", 0.62)),
                    "max_mahalanobis_sq_locked": float(reid_cfg.get("max_mahalanobis_sq_locked", 12.0)),
                    "max_mahalanobis_sq_reacq": float(reid_cfg.get("max_mahalanobis_sq_reacq", 25.0)),
                }
            ],
        )
    )

    # 10. Rolling 3D Voxel Grid + 54-Primitive Horizon-Extrapolated LOS-Aware Forest Lattice Planner
    actions.append(
        Node(
            package="forest_lattice_planner",
            executable="lattice_planner_node",
            name="lattice_planner_node",
            output="screen",
            parameters=[
                {
                    "use_sim_time": True,
                    "standoff_distance_m": float(plan_cfg.get("standoff_distance_m", 3.4)),
                    "desired_agl_m": float(sim_cfg.get("flight_altitude_agl_m", 1.85)),
                    "max_speed_m_s": float(plan_cfg.get("max_speed_m_s", 3.8)),
                    "max_accel_m_s2": float(plan_cfg.get("max_accel_m_s2", 3.8)),
                    "horizon_sec": float(plan_cfg.get("horizon_sec", 1.8)),
                    "robot_radius_m": float(plan_cfg.get("robot_radius_m", 0.50)),
                    "hard_clearance_m": float(plan_cfg.get("hard_clearance_m", 0.48)),
                    "preferred_clearance_m": float(plan_cfg.get("preferred_clearance_m", 1.15)),
                    "human_keepout_radius_m": float(plan_cfg.get("human_keepout_radius_m", 2.0)),
                    "min_alt_agl_m": float(sim_cfg.get("min_altitude_agl_m", 1.30)),
                    "max_alt_agl_m": float(sim_cfg.get("max_altitude_agl_m", 2.60)),
                }
            ],
        )
    )

    # 11. Optional Foxglove Studio WebSocket Bridge
    if foxglove:
        actions.append(
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                name="foxglove_bridge",
                parameters=[{"use_sim_time": True, "port": 8765}],
                output="screen",
            )
        )

    # 12. Optional MCAP rosbag2 recording (excludes heavy raw RGB/depth streams)
    if record_mcap:
        bag_dir = repo_root / "results" / "bags" / scenario
        bag_dir.parent.mkdir(parents=True, exist_ok=True)
        topics = [
            "/icp_odom",
            "/odom/fused",
            "/px4/odom_enu",
            "/px4/agl_m",
            "/target/ekf_pose",
            "/target/state_json",
            "/gt/target_pose",
            "/gt/actors_json",
            "/diagnostics/fps",
            "/diagnostics/latency_ms",
            "/diagnostics/standoff_m",
            "/diagnostics/min_tree_clearance_m",
            "/planner/selected_path",
            "/planner/cmd_vel_yaw",
        ]
        actions.append(
            ExecuteProcess(
                cmd=["ros2", "bag", "record", "-s", "mcap", "-o", str(bag_dir)] + topics,
                output="screen",
                name="mcap_recorder",
            )
        )

    return actions


def generate_launch_description():
    """Declare CLI launch arguments and delegate process wiring to ``_launch_setup``."""
    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="test_environment"),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("record_mcap", default_value="false"),
        DeclareLaunchArgument("auto_arm", default_value="true"),
        DeclareLaunchArgument("foxglove", default_value="true"),
        OpaqueFunction(function=_launch_setup),
    ])
