# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import copy
import dataclasses
import random
import torch

from isaaclab.assets import RigidObjectCfg, ArticulationCfg, DeformableObjectCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.sim as sim_utils  # For the debug visualization
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.manager_based.manipulation.lift import mdp
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from SO_100.config.so_101_base_env import SO101BaseEnvCfg
from SO_100.config.so_101_cfg import SO101_CFG, SO101_RGB_SENSOR, SO101_DEPTH_SENSOR, CAMERA_MOUNT_RGB_SENSOR, SO101_GRIPPER_CONTACT_FORCES # isort: skip

from SO_100.config import mdp
from . import mdp

##
# Pre-defined configs
##
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip
# from .SO100 import SO100_CFG  # Corrected import # isort: skip


##
# Defines Objects
##
mesh_cfg = {
    'Cuboid': sim_utils.MeshCuboidCfg(size=(0.05, 0.05, 0.05),
            deformable_props=sim_utils.DeformableBodyPropertiesCfg(rest_offset=0.0, contact_offset=0.001),
            physics_material=sim_utils.DeformableBodyMaterialCfg(poissons_ratio=0.4, youngs_modulus=1e5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0))),
    'Cylinder': sim_utils.MeshCylinderCfg(radius=0.03, height=0.05,
            deformable_props=sim_utils.DeformableBodyPropertiesCfg(rest_offset=0.0, contact_offset=0.001),
            physics_material=sim_utils.DeformableBodyMaterialCfg(poissons_ratio=0.4, youngs_modulus=1e5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0))),
    'Sphere': sim_utils.MeshSphereCfg(radius=0.03,
            deformable_props=sim_utils.DeformableBodyPropertiesCfg(rest_offset=0.0, contact_offset=0.001),
            physics_material=sim_utils.DeformableBodyMaterialCfg(poissons_ratio=0.4, youngs_modulus=1e5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0)))
}

mesh_initial_state = {
    'Cuboid': DeformableObjectCfg.InitialStateCfg(pos=(0.0, -0.2, 0.017), rot=(1.0, 0.0, 0.0, 0.0)),
    'Cylinder': DeformableObjectCfg.InitialStateCfg(pos=(0.0, -0.2, 0.017),rot=(0.7071, 0.0, 0.0, 0.7071)),
    'Sphere': DeformableObjectCfg.InitialStateCfg(pos=(0.0, -0.2, 0.017), rot=(1.0, 0.0, 0.0, 0.0)),
}

##
# MDP settings
##s

@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # Reaching reward with lower weight
    reaching_object = RewTerm(func=mdp.object_ee_distance, params={"std": 0.05}, weight=20.0)

    # Contact Force reward with medium weight
    contact_lift = RewTerm(func=mdp.object_lifted_contact_force, params={"min_force": 5.0, "max_force": 25.0}, weight=5.0)

    # Lifting reward with higher weight
    lifting_object = RewTerm(func=mdp.object_is_lifted, params={"minimal_height": 0.02}, weight=10.0)

    # Action penalty to encourage smooth movements
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)

    # Joint velocity penalty to prevent erratic movements
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")}
    )


# @configclass
class CurriculumCfg:
#     """Curriculum terms for the MDP."""

    # Stage 1: Focus on reaching
    # Start with higher reaching reward, then gradually decrease it
    reaching_reward = CurrTerm(
        func=mdp.modify_reward_weight, 
        params={"term_name": "reaching_object", "weight": 25.0, "num_steps": 6000}
    )

    # Stage 2: Focus on being in force range
    # Start with lower contact reward, then gradually increase it
    contact_reward = CurrTerm(
        func=mdp.modify_reward_weight, 
        params={"term_name": "contact_lift", "weight": 5.0, "num_steps": 6000}
    )

    # Stage 3: Transition to lifting
    # Start with lower lifting reward, gradually increase to encourage lifting behavior
    lifting_reward = CurrTerm(
        func=mdp.modify_reward_weight, 
        params={"term_name": "lifting_object", "weight": 10.0, "num_steps": 8000}
    )

    # Stage 5: Stabilize the policy
    # Gradually increase action penalties to encourage smoother, more stable movements
    action_rate = CurrTerm(
        func=mdp.modify_reward_weight, 
        params={"term_name": "action_rate", "weight": -5e-4, "num_steps": 12000}
    )

    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight, 
        params={"term_name": "joint_vel", "weight": -5e-4, "num_steps": 12000}
    )


##
# Environment configuration
##
@configclass
class SO101ParcelEnvCfg(SO101BaseEnvCfg):
    """Configuration for the lifting environment."""
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()


@configclass
class SO101ParcelHandlingEnvCfg(SO101ParcelEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Set SO101 as robot
        _robot_cfg = dataclasses.replace(SO101_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        # Set initial rotation if needed
        if _robot_cfg.init_state is None:
            _robot_cfg.init_state = ArticulationCfg.InitialStateCfg()
        self.scene.robot = _robot_cfg

#        self.scene.robot_rgb = dataclasses.replace(SO101_RGB_SENSOR, prim_path="{ENV_REGEX_NS}/Robot/gripper/gripper_camera_mount/camera_bottom_screw_frame/camera_link/camera_color_frame/camera_color_optical_frame/Camera_RGB")
#        self.scene.robot_depth = dataclasses.replace(SO101_DEPTH_SENSOR, prim_path="{ENV_REGEX_NS}/Robot/gripper/gripper_camera_mount/camera_bottom_screw_frame/camera_link/camera_depth_frame/camera_depth_optical_frame/Camera_Depth")
#        self.scene.robot_mount_rgb = dataclasses.replace(CAMERA_MOUNT_RGB_SENSOR, prim_path="{ENV_REGEX_NS}/Robot/base/robot_mount/innomaker_cam_link/innomaker_optical_frame/innomaker_RGB")
        
        # Set actions for the specific robot type (SO100)
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"],
            scale=0.5,
            use_default_offset=True
        )

        # Set gripper action with wider range for better visibility
        self.actions.gripper_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["Jaw"],
            scale=1.0,
            use_default_offset=True,
        )
                
        # Set the body name for the end effector
        self.commands.object_pose.body_name = "gripper"
        # Disable debug visualization for the target pose command
        self.commands.object_pose.debug_vis = False

        # Spawn one random cube deformable object, this is to simulate a fragil package
        # There will be 3 types that can be spawn randomly
        # Cube, Cylinder and Sphere 

        selected_mesh_name = random.choice(list(mesh_cfg.keys()))
        self.scene.object = DeformableObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=mesh_initial_state[selected_mesh_name],
            spawn=mesh_cfg[selected_mesh_name],
            debug_vis=True,
        )
        self.scene.robot_contact_force = dataclasses.replace(SO101_GRIPPER_CONTACT_FORCES, prim_path="{ENV_REGEX_NS}/Robot/gripper", filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],)

        # Configure end-effector marker
        marker_cfg = copy.deepcopy(FRAME_MARKER_CFG)
        # Properly replace the frame marker configuration
        marker_cfg.markers = {
            "frame": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/frame_prim.usd",
                scale=(0.05, 0.05, 0.05),
            )
        }
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        
        # Updated FrameTransformerCfg for alternate USD structure
        self.scene.ee_frame = FrameTransformerCfg(
            # Original path in comments for reference
            # prim_path="{ENV_REGEX_NS}/Robot/SO_100/SO_5DOF_ARM100_05d_SLDASM/Base",
            # Updated path for the new USD structure
            prim_path="{ENV_REGEX_NS}/Robot/base",
            debug_vis=True,  # Enable visualization
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    # Original path in comments for referContact Sensor Rewardence
                    # prim_path="{ENV_REGEX_NS}/Robot/SO_100/SO_5DOF_ARM100_05d_SLDASM/Fixed_Gripper",
                    # Updated path for the new USD structure
                    prim_path="{ENV_REGEX_NS}/Robot/gripper",
                    name="end_effector",
                    offset=OffsetCfg(
                        pos=(0.0, 0.0, -0.1),
                        rot = (0.0, -0.7071, 0.7071, 0.0)
                    ),
                ),
            ],
        )

        # Configure cube marker with different color and path
        # FIXLATER: FrameTransformerCfg dont work on DeformableObjectCfg
        # cube_marker_cfg = copy.deepcopy(FRAME_MARKER_CFG)
        # cube_marker_cfg.markers = {
        #     "frame": sim_utils.UsdFileCfg(
        #         usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/frame_prim.usd",
        #         scale=(0.05, 0.05, 0.05),
        #         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        #     )
        # }
        # cube_marker_cfg.prim_path = "/Visuals/CubeFrameMarker"
        
        # self.scene.marker = FrameTransformerCfg(
        #     prim_path="{ENV_REGEX_NS}/ObjectProxy",
        #     debug_vis=True,
        #     visualizer_cfg=cube_marker_cfg,
        #     target_frames=[
        #         FrameTransformerCfg.FrameCfg(
        #             prim_path="{ENV_REGEX_NS}/ObjectProxy",
        #             name="cube",
        #             offset=OffsetCfg(
        #                 pos=(0.0, 0.0, 0.0),
        #             ),
        #         ),
        #     ],
        # )

    def pre_physics_step(self, actions):
        super().pre_physics_step(actions)

        # Check contact_sensor and lifting reward metric
        contact = self.mdp_manager.get_reward_value("contact_lift")
        lifted = self.mdp_manager.get_reward_value("lifting_object")

        # Suppress gripper closing in follwing conditions:
        #   - contact force between 5N and 25N (reward equals 1)
        #   - lifting reward > 0.8
        should_hold = (contact == 1) & (lifted > 0.8)
        if should_hold.any():
            gripper_idx = self.actions.gripper_action.action_indices
            actions[should_hold, gripper_idx] = 0.0 

@configclass
class SO101ParcelHandlingEnvCfg_PLAY(SO101ParcelHandlingEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False