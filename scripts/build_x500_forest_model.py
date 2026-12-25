#!/usr/bin/env python3
"""Create the x500_forest Gazebo Harmonic model SDF from PX4's x500_base model.

Adds:
  - 2-axis stabilized gimbal (gimbal_roll_link -> gimbal_pitch_link) with joint position controllers
  - RGB-D camera (640x480 @ 30 Hz, HFOV 75 deg, depth 0.3..18.0 m) on gimbal_pitch_link
  - 16-beam 3D gpu_lidar (360x16, +/-15 deg, 15 Hz, 0.35..30.0 m) on lidar_link
  - Downward ToF rangefinder (1x1 ray -Z, 50 Hz, 0.08..15.0 m)
  - JointStatePublisher for dynamic camera_optical_frame TF
"""

import os
from pathlib import Path

RUNTIME_DIR = Path(os.environ.get("FOREST_RUNTIME_DIR", str(Path.home() / "forest_runtime")))
PX4_MODELS = RUNTIME_DIR / "PX4-Autopilot" / "Tools" / "simulation" / "gz" / "models"
REPO_MODELS = Path(__file__).resolve().parent.parent / "src" / "forest_sim_bringup" / "models"
OUT_DIR = REPO_MODELS / "x500_forest"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Write model.config
    (OUT_DIR / "model.config").write_text("""<?xml version="1.0"?>
<model>
  <name>x500_forest</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>PX4 x500 quadrotor with 2-axis gimbal RGB-D camera, 16-ch 3D gpu_lidar, and downward ToF rangefinder</description>
</model>
""")

    base_uri = "model://x500_base"
    if not (PX4_MODELS / "x500_base" / "model.sdf").exists():
        print(f"[warn] {PX4_MODELS}/x500_base/model.sdf not found yet; writing model.sdf referencing model://x500_base anyway.")

    model_sdf = f"""<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9">
  <model name="x500_forest">
    <include merge="true">
      <uri>{base_uri}</uri>
    </include>

    <!-- 16-Beam 3D GPU LiDAR (feeds rtabmap ICP odometry + 3D voxel lattice planner) -->
    <link name="lidar_link">
      <pose relative_to="base_link">0 0 0.11 0 0 0</pose>
      <inertial>
        <mass>0.09</mass>
        <inertia><ixx>0.0001</ixx><iyy>0.0001</iyy><izz>0.0001</izz></inertia>
      </inertial>
      <visual name="lidar_puck">
        <geometry><cylinder><radius>0.042</radius><length>0.055</length></cylinder></geometry>
        <material><ambient>0.12 0.14 0.16 1</ambient><diffuse>0.18 0.20 0.24 1</diffuse><specular>0.4 0.4 0.4 1</specular></material>
      </visual>
      <sensor name="lidar_3d" type="gpu_lidar">
        <always_on>true</always_on>
        <update_rate>15</update_rate>
        <topic>/lidar</topic>
        <gz_frame_id>lidar_link</gz_frame_id>
        <lidar>
          <scan>
            <horizontal><samples>360</samples><resolution>1</resolution><min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal>
            <vertical><samples>16</samples><resolution>1</resolution><min_angle>-0.2618</min_angle><max_angle>0.2618</max_angle></vertical>
          </scan>
          <range><min>0.35</min><max>30.0</max><resolution>0.01</resolution></range>
          <noise><type>gaussian</type><mean>0.0</mean><stddev>0.015</stddev></noise>
        </lidar>
      </sensor>
    </link>
    <joint name="lidar_joint" type="fixed">
      <parent>base_link</parent>
      <child>lidar_link</child>
    </joint>

    <!-- Downward ToF Rangefinder for AGL altitude regulation over uneven terrain -->
    <link name="rangefinder_link">
      <pose relative_to="base_link">0 0 -0.06 0 1.570796 0</pose>
      <inertial>
        <mass>0.01</mass>
        <inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz></inertia>
      </inertial>
      <sensor name="downward_tof" type="gpu_lidar">
        <always_on>true</always_on>
        <update_rate>40</update_rate>
        <topic>/rangefinder/range</topic>
        <gz_frame_id>rangefinder_link</gz_frame_id>
        <lidar>
          <scan>
            <horizontal><samples>1</samples><resolution>1</resolution><min_angle>0</min_angle><max_angle>0</max_angle></horizontal>
            <vertical><samples>1</samples><resolution>1</resolution><min_angle>0</min_angle><max_angle>0</max_angle></vertical>
          </scan>
          <range><min>0.08</min><max>15.0</max><resolution>0.01</resolution></range>
        </lidar>
      </sensor>
    </link>
    <joint name="rangefinder_joint" type="fixed">
      <parent>base_link</parent>
      <child>rangefinder_link</child>
    </joint>

    <!-- 2-Axis Roll/Pitch Stabilized Gimbal + RGB-D Camera -->
    <link name="gimbal_roll_link">
      <pose relative_to="base_link">0.12 0 -0.04 0 0 0</pose>
      <inertial>
        <mass>0.03</mass>
        <inertia><ixx>2e-5</ixx><iyy>2e-5</iyy><izz>2e-5</izz></inertia>
      </inertial>
      <visual name="roll_yoke">
        <geometry><box><size>0.025 0.045 0.025</size></box></geometry>
        <material><ambient>0.15 0.15 0.16 1</ambient><diffuse>0.2 0.2 0.22 1</diffuse></material>
      </visual>
    </link>
    <joint name="gimbal_roll_joint" type="revolute">
      <parent>base_link</parent>
      <child>gimbal_roll_link</child>
      <axis>
        <xyz>1 0 0</xyz>
        <limit><lower>-0.60</lower><upper>0.60</upper><effort>2.0</effort><velocity>4.0</velocity></limit>
        <dynamics><damping>0.05</damping></dynamics>
      </axis>
    </joint>

    <link name="gimbal_pitch_link">
      <pose relative_to="gimbal_roll_link">0.02 0 0 0 0 0</pose>
      <inertial>
        <mass>0.045</mass>
        <inertia><ixx>3e-5</ixx><iyy>3e-5</iyy><izz>3e-5</izz></inertia>
      </inertial>
      <visual name="cam_body">
        <geometry><box><size>0.032 0.09 0.026</size></box></geometry>
        <material><ambient>0.1 0.1 0.12 1</ambient><diffuse>0.14 0.15 0.18 1</diffuse></material>
      </visual>
      <sensor name="rgbd_cam" type="rgbd_camera">
        <always_on>true</always_on>
        <update_rate>30</update_rate>
        <topic>/rgbd</topic>
        <gz_frame_id>camera_optical_frame</gz_frame_id>
        <camera>
          <horizontal_fov>1.309</horizontal_fov>
          <image><width>640</width><height>480</height><format>R8G8B8</format></image>
          <clip><near>0.30</near><far>40.0</far></clip>
          <depth_camera><clip><near>0.30</near><far>18.0</far></clip></depth_camera>
        </camera>
      </sensor>
    </link>
    <joint name="gimbal_pitch_joint" type="revolute">
      <parent>gimbal_roll_link</parent>
      <child>gimbal_pitch_link</child>
      <axis>
        <xyz>0 1 0</xyz>
        <limit><lower>-0.45</lower><upper>1.22</upper><effort>2.0</effort><velocity>4.0</velocity></limit>
        <dynamics><damping>0.05</damping></dynamics>
      </axis>
    </joint>

    <!-- Joint position controllers for 50 Hz attitude-stabilized gimbal -->
    <plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">
      <joint_name>gimbal_roll_joint</joint_name>
      <topic>/x500_forest/gimbal/cmd_roll</topic>
      <p_gain>1.8</p_gain><i_gain>0.0</i_gain><d_gain>0.12</d_gain>
    </plugin>
    <plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">
      <joint_name>gimbal_pitch_joint</joint_name>
      <topic>/x500_forest/gimbal/cmd_pitch</topic>
      <p_gain>1.8</p_gain><i_gain>0.0</i_gain><d_gain>0.12</d_gain>
    </plugin>
    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">
      <topic>/x500_forest/joint_states</topic>
      <joint_name>gimbal_roll_joint</joint_name>
      <joint_name>gimbal_pitch_joint</joint_name>
    </plugin>

    <!-- Multicopter motor plugins matching PX4 airframe 4001/4002 x500 -->
    <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
      <jointName>rotor_0_joint</jointName>
      <linkName>rotor_0</linkName>
      <turningDirection>ccw</turningDirection>
      <timeConstantUp>0.0125</timeConstantUp>
      <timeConstantDown>0.025</timeConstantDown>
      <maxRotVelocity>1000.0</maxRotVelocity>
      <motorConstant>8.54858e-06</motorConstant>
      <momentConstant>0.016</momentConstant>
      <commandSubTopic>command/motor_speed</commandSubTopic>
      <motorNumber>0</motorNumber>
      <rotorDragCoefficient>8.06428e-05</rotorDragCoefficient>
      <rollingMomentCoefficient>1e-06</rollingMomentCoefficient>
      <rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>
      <motorType>velocity</motorType>
    </plugin>
    <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
      <jointName>rotor_1_joint</jointName>
      <linkName>rotor_1</linkName>
      <turningDirection>ccw</turningDirection>
      <timeConstantUp>0.0125</timeConstantUp>
      <timeConstantDown>0.025</timeConstantDown>
      <maxRotVelocity>1000.0</maxRotVelocity>
      <motorConstant>8.54858e-06</motorConstant>
      <momentConstant>0.016</momentConstant>
      <commandSubTopic>command/motor_speed</commandSubTopic>
      <motorNumber>1</motorNumber>
      <rotorDragCoefficient>8.06428e-05</rotorDragCoefficient>
      <rollingMomentCoefficient>1e-06</rollingMomentCoefficient>
      <rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>
      <motorType>velocity</motorType>
    </plugin>
    <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
      <jointName>rotor_2_joint</jointName>
      <linkName>rotor_2</linkName>
      <turningDirection>cw</turningDirection>
      <timeConstantUp>0.0125</timeConstantUp>
      <timeConstantDown>0.025</timeConstantDown>
      <maxRotVelocity>1000.0</maxRotVelocity>
      <motorConstant>8.54858e-06</motorConstant>
      <momentConstant>0.016</momentConstant>
      <commandSubTopic>command/motor_speed</commandSubTopic>
      <motorNumber>2</motorNumber>
      <rotorDragCoefficient>8.06428e-05</rotorDragCoefficient>
      <rollingMomentCoefficient>1e-06</rollingMomentCoefficient>
      <rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>
      <motorType>velocity</motorType>
    </plugin>
    <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
      <jointName>rotor_3_joint</jointName>
      <linkName>rotor_3</linkName>
      <turningDirection>cw</turningDirection>
      <timeConstantUp>0.0125</timeConstantUp>
      <timeConstantDown>0.025</timeConstantDown>
      <maxRotVelocity>1000.0</maxRotVelocity>
      <motorConstant>8.54858e-06</motorConstant>
      <momentConstant>0.016</momentConstant>
      <commandSubTopic>command/motor_speed</commandSubTopic>
      <motorNumber>3</motorNumber>
      <rotorDragCoefficient>8.06428e-05</rotorDragCoefficient>
      <rollingMomentCoefficient>1e-06</rollingMomentCoefficient>
      <rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>
      <motorType>velocity</motorType>
    </plugin>
  </model>
</sdf>
"""
    (OUT_DIR / "model.sdf").write_text(model_sdf)
    print(f"[x500_forest] Wrote {OUT_DIR / 'model.sdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
