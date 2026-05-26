import math
import os

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.tasks.locomotion.amp.mdp as mdp
from legged_lab.tasks.locomotion.amp.amp_env_cfg import LocomotionAmpEnvCfg
from legged_lab import LEGGED_LAB_ROOT_DIR

from legged_lab.assets.t800 import T800_CFG

# 6 key body points used by the AMP discriminator (ankles / wrists / shoulders)
KEY_BODY_NAMES = [
    "LINK_ANKLE_ROLL_L",
    "LINK_ANKLE_ROLL_R",
    "LINK_WRIST_END_L",
    "LINK_WRIST_END_R",
    "LINK_SHOULDER_ROLL_L",
    "LINK_SHOULDER_ROLL_R",
]
ANIMATION_TERM_NAME = "animation"
AMP_NUM_STEPS = 4


@configclass
class T800AmpRewards:
    """Reward terms for T800 AMP."""

    # task
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )

    # penalties
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-2.0e-6)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.005)

    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_ANKLE_PITCH.*", ".*_ANKLE_ROLL.*"]
            )
        },
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_HIP_YAW.*", ".*_HIP_ROLL.*"])
        },
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_SHOULDER_.*", ".*_ELBOW_.*"]
            )
        },
    )
    joint_deviation_torso = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="J12_TORSO_YAW")},
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["LINK_FOOT_L", "LINK_FOOT_R"]
            ),
            "threshold": 0.4,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["LINK_FOOT_L", "LINK_FOOT_R"]
            ),
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["LINK_FOOT_L", "LINK_FOOT_R"]
            ),
        },
    )
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)


@configclass
class T800AmpEnvCfg(LocomotionAmpEnvCfg):
    """AMP environment configuration for EngineAI T800."""

    rewards: T800AmpRewards = T800AmpRewards()

    def __post_init__(self):
        super().__post_init__()

        # ── robot ──────────────────────────────────────────────
        self.scene.robot = T800_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # ── motion data ────────────────────────────────────────
        # Place converted .pkl files under data/MotionData/t800/amp/
        # then list their stem names in motion_data_weights.
        self.motion_data.motion_dataset.motion_data_dir = os.path.join(
            LEGGED_LAB_ROOT_DIR, "data", "MotionData", "t800", "amp"
        )
        self.motion_data.motion_dataset.motion_data_weights = {}

        # ── animation ──────────────────────────────────────────
        self.animation.animation.num_steps_to_use = AMP_NUM_STEPS

        # ── observations: wire up key-body names ───────────────
        key_body_cfg = SceneEntityCfg(
            name="robot", body_names=KEY_BODY_NAMES, preserve_order=True
        )
        self.observations.policy.key_body_pos_b.params = {"asset_cfg": key_body_cfg}
        self.observations.critic.key_body_pos_b.params = {"asset_cfg": key_body_cfg}
        self.observations.disc.key_body_pos_b.params = {"asset_cfg": key_body_cfg}
        self.observations.disc.history_length = AMP_NUM_STEPS

        self.observations.disc_demo.ref_root_local_rot_tan_norm.params["animation"] = ANIMATION_TERM_NAME
        self.observations.disc_demo.ref_root_ang_vel_b.params["animation"] = ANIMATION_TERM_NAME
        self.observations.disc_demo.ref_joint_pos.params["animation"] = ANIMATION_TERM_NAME
        self.observations.disc_demo.ref_joint_vel.params["animation"] = ANIMATION_TERM_NAME
        self.observations.disc_demo.ref_key_body_pos_b.params["animation"] = ANIMATION_TERM_NAME

        # ── events ─────────────────────────────────────────────
        self.events.add_base_mass.params["asset_cfg"].body_names = "LINK_BASE"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ["LINK_BASE"]
        self.events.reset_from_ref.params = {
            "animation": ANIMATION_TERM_NAME,
            "height_offset": 0.1,
        }

        # ── commands ───────────────────────────────────────────
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 3.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.ranges.heading = (-math.pi, math.pi)

        # ── curriculum ─────────────────────────────────────────
        self.curriculum.lin_vel_cmd_levels = None
        self.curriculum.ang_vel_cmd_levels = None

        # ── terminations ───────────────────────────────────────
        self.terminations.base_contact.params["sensor_cfg"].body_names = [
            "LINK_BASE",
            "LINK_TORSO_YAW",
            "LINK_HIP_PITCH_L",
            "LINK_HIP_PITCH_R",
        ]


@configclass
class T800AmpEnvCfg_PLAY(T800AmpEnvCfg):

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 48
        self.scene.env_spacing = 2.5

        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 3.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)

        self.events.reset_from_ref = None
