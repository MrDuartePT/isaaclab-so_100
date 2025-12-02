# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the SO101 5-DOF robot arm for livestream.

The following configurations are available:

* :obj:`SO101_CFG`: SO101 robot arm configuration.

"""

import os
import math

import numpy as np
#from ament_index_python.packages import get_package_share_directory
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg


#usd_package = get_package_share_directory("so101_description")
#SO101_USD_PATH=os.path.join(usd_package, "urdf", "isaacsim", "so101_cm_ohc.usd")
SO101_USD_PATH="/workspaces/ros2-rob-trsa-template/so101_ws/src/so101_description/urdf/isaacsim/so101.usd"

##
# Configuration
##

SO101_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=SO101_USD_PATH,
        activate_contact_sensors=True,  # Adjust based on need
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,  # Default to False, adjust if needed
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "Rotation": 0.0,
            "Pitch": 0.5,
            "Elbow": 0.0,
            "Wrist_Pitch": 0.0,
            "Wrist_Roll": 0.0,
            "Jaw": 0.3,  # Change from 0.5 to 0.3 (middle position) to make movement more apparent
        },
        # Set initial joint velocities to zero
        joint_vel={".*": 0.0},
    ),
    actuators={
        # Grouping arm joints, adjust limits as needed
        # Shoulder rotation moves: ALL mass (~0.8kg total)
        "shoulder_rotation": ImplicitActuatorCfg(
            joint_names_expr=["Rotation"],
            effort_limit=1.9,
            velocity_limit_sim=1.5,
            stiffness=200.0,    # Highest - moves all mass
            damping=80.0,
        ),
        # Shoulder pitch moves: Everything except base (~0.65kg)
        "shoulder_pitch": ImplicitActuatorCfg(
            joint_names_expr=["Pitch"],
            effort_limit=1.9,
            velocity_limit_sim=1.5,
            stiffness=170.0,    # Slightly less than rotation
            damping=65.0,
        ),
        # Elbow moves: Lower arm, wrist, gripper (~0.38kg)
        "elbow": ImplicitActuatorCfg(
            joint_names_expr=["Elbow"],
            effort_limit=1.9,
            velocity_limit_sim=1.5,
            stiffness=120.0,    # Reduced based on less mass
            damping=45.0,
        ),
        # Wrist pitch moves: Wrist and gripper (~0.24kg)
        "wrist_pitch": ImplicitActuatorCfg(
            joint_names_expr=["Wrist_Pitch"],
            effort_limit=1.9,
            velocity_limit_sim=1.5,
            stiffness=80.0,     # Reduced for less mass
            damping=30.0,
        ),
        # Wrist roll moves: Gripper assembly (~0.14kg)
        "wrist_roll": ImplicitActuatorCfg(
            joint_names_expr=["Wrist_Roll"],
            effort_limit=1.9,
            velocity_limit_sim=1.5,
            stiffness=50.0,     # Low mass to move
            damping=20.0,
        ),
        # Gripper moves: Only moving jaw (~0.034kg)
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["Jaw"],
            effort_limit=2.5,    # Increased from 1.9 to 2.5 for stronger grip
            velocity_limit_sim=1.5,
            stiffness=60.0,     # Increased from 25.0 to 60.0 for more reliable closing
            damping=20.0,       # Increased from 10.0 to 20.0 for stability
        ),
    },
    # Using default soft limits
    soft_joint_pos_limit_factor=1.0,
)

# Depth camera
SO101_DEPTH_SENSOR = CameraCfg(
    update_period=1 / 30,
    width=1280,
    height=720,
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=0.188,
        focus_distance=1.22,
        horizontal_aperture=0.261,
        vertical_aperture=0.146,
        clipping_range=(0.01, 1000000),
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(0.7071, 0.0, 0.0, 0.0)
    ),
)

# RGB Camera
SO101_RGB_SENSOR = CameraCfg(
    update_period=1/30,
    width=1920,
    height=1080,
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=0.188,
        focus_distance=1.22,
        horizontal_aperture=0.261,
        vertical_aperture=0.146,
        clipping_range=(0.01, 1000000),
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(0.7071, 0.0, 0.0, 0.0)
    ),
)
# Datasheet: https://github.com/INNO-MAKER/U20CAM-1080P-S1/blob/main/U20CAM-1080P-S1%20UserManual-v1.1.pdf
CAMERA_MOUNT_RGB_SENSOR = CameraCfg(
    update_period=1/30,
    width=1920,
    height=1080,
    spawn=sim_utils.PinholeCameraCfg(
        f_stop=2.3,
        focal_length=0.280,
        focus_distance=0.17,
        horizontal_aperture=0.743,
        vertical_aperture=4.2,
        clipping_range=(0.05, 1000),
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(0.7071, 0.7071, 0.0, 0.0)
    ),
)

SO101_GRIPPER_CONTACT_FORCES = ContactSensorCfg(
    update_period=0.0,
    history_length=6,
    debug_vis=True,
)

"""Configuration of SO101 robot arm."""
# Removed FRANKA_PANDA_HIGH_PD_CFG as it's not applicable
