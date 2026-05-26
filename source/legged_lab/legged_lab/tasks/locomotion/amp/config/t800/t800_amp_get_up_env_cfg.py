import os

from dataclasses import MISSING

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import legged_lab.tasks.locomotion.amp.mdp as mdp
from legged_lab.tasks.locomotion.amp.amp_env_cfg import LocomotionAmpEnvCfg
from legged_lab import LEGGED_LAB_ROOT_DIR
from legged_lab.assets.t800 import T800_CFG

KEY_BODY_NAMES = [
    "LINK_ANKLE_ROLL_L",
    "LINK_ANKLE_ROLL_R",
    "LINK_WRIST_END_L",
    "LINK_WRIST_END_R",
    "LINK_SHOULDER_ROLL_L",
    "LINK_SHOULDER_ROLL_R",
]
ANIMATION_TERM_NAME = "animation"
AMP_NUM_STEPS = 10          # 起身动作跨度较长，需要更多历史帧
BASE_BODY_NAME = "LINK_BASE"
TARGET_BASE_HEIGHT_PHASE3 = 0.65   # 高于此高度才激活站立奖励
BASE_HEIGHT_TARGET = 0.80          # T800 站立目标高度


@configclass
class CommandsCfg:
    # 初始给一个向上的辅助力，随训练进展由 curriculum 逐步减小到 0
    force_command = mdp.ForceCommandCfg(
        force=200.0,
        resampling_time_range=[100.0, 100.0],
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        root_local_rot_tan_norm = ObsTerm(func=mdp.root_local_rot_tan_norm, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(func=mdp.joint_pos, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)
        key_body_pos_b = ObsTerm(
            func=mdp.key_body_pos_b,
            params=MISSING,
            noise=Unoise(n_min=-0.08, n_max=0.08),
        )

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        root_local_rot_tan_norm = ObsTerm(func=mdp.root_local_rot_tan_norm)
        root_height = ObsTerm(func=mdp.base_pos_z)
        joint_pos = ObsTerm(func=mdp.joint_pos)
        joint_vel = ObsTerm(func=mdp.joint_vel)
        actions = ObsTerm(func=mdp.last_action)
        key_body_pos_b = ObsTerm(func=mdp.key_body_pos_b, params=MISSING)

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()

    @configclass
    class DiscriminatorCfg(ObsGroup):
        root_local_rot_tan_norm = ObsTerm(func=mdp.root_local_rot_tan_norm)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos)
        joint_vel = ObsTerm(func=mdp.joint_vel)
        key_body_pos_b = ObsTerm(func=mdp.key_body_pos_b, params=MISSING)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.concatenate_dim = -1
            self.history_length = 10
            self.flatten_history_dim = False

    disc: DiscriminatorCfg = DiscriminatorCfg()

    @configclass
    class DiscriminatorDemoCfg(ObsGroup):
        ref_root_local_rot_tan_norm = ObsTerm(
            func=mdp.ref_root_local_rot_tan_norm,
            params={"animation": MISSING, "flatten_steps_dim": False},
        )
        ref_root_ang_vel_b = ObsTerm(
            func=mdp.ref_root_ang_vel_b,
            params={"animation": MISSING, "flatten_steps_dim": False},
        )
        ref_joint_pos = ObsTerm(
            func=mdp.ref_joint_pos,
            params={"animation": MISSING, "flatten_steps_dim": False},
        )
        ref_joint_vel = ObsTerm(
            func=mdp.ref_joint_vel,
            params={"animation": MISSING, "flatten_steps_dim": False},
        )
        ref_key_body_pos_b = ObsTerm(
            func=mdp.ref_key_body_pos_b,
            params={"animation": MISSING, "flatten_steps_dim": False},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.concatenate_dim = -1

    disc_demo: DiscriminatorDemoCfg = DiscriminatorDemoCfg()


@configclass
class EventsCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_BODY_NAME),
            "mass_distribution_params": (-1.0, 1.0),
            "operation": "add",
        },
    )
    # 每次 reset 时施加向上辅助力（随课程逐渐减小）
    apply_force = EventTerm(
        func=mdp.apply_force,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[BASE_BODY_NAME])},
    )
    reset_from_ref = EventTerm(
        func=mdp.reset_from_ref,
        mode="reset",
        params=MISSING,
    )


@configclass
class RewardsCfg:
    # 正则化惩罚（全程有效）
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-2.0e-6)
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)

    # 以下奖励仅在 base_height > TARGET_BASE_HEIGHT_PHASE3 时激活（即站起来之后）
    ang_vel_xy = RewTerm(
        func=mdp.ang_vel_xy,
        weight=2.0,
        params={
            "target_base_height_phase3": TARGET_BASE_HEIGHT_PHASE3,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    lin_vel_xy = RewTerm(
        func=mdp.lin_vel_xy,
        weight=2.0,
        params={
            "target_base_height_phase3": TARGET_BASE_HEIGHT_PHASE3,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    target_orientation = RewTerm(
        func=mdp.target_orientation,
        weight=2.0,
        params={
            "target_base_height_phase3": TARGET_BASE_HEIGHT_PHASE3,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    target_base_height = RewTerm(
        func=mdp.target_base_height,
        weight=5.0,
        params={
            "base_height_target": BASE_HEIGHT_TARGET,
            "target_base_height_phase3": TARGET_BASE_HEIGHT_PHASE3,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    target_joint_deviation_l2 = RewTerm(
        func=mdp.target_joint_deviation_l2,
        weight=-0.1,
        params={
            "target_base_height_phase3": TARGET_BASE_HEIGHT_PHASE3,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


@configclass
class TerminationsCfg:
    # 只有超时才终止，不因倒地终止（机器人需要从倒地状态恢复）
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    # 当 target_base_height 奖励足够高时，自动降低辅助力
    force_level = CurrTerm(
        func=mdp.force_level,
        params={"reward_term_name": "target_base_height"},
    )


@configclass
class T800AmpGetUpEnvCfg(LocomotionAmpEnvCfg):
    """AMP get-up (fall recovery) environment configuration for EngineAI T800."""

    observations = ObservationsCfg()
    commands = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations = TerminationsCfg()
    events = EventsCfg()
    curriculum = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = T800_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # 起身动作数据目录（需要先用转换脚本生成 .pkl 文件）
        self.motion_data.motion_dataset.motion_data_dir = os.path.join(
            LEGGED_LAB_ROOT_DIR, "data", "MotionData", "t800", "get_up"
        )
        # 填入转换后的起身动作文件名（不带 .pkl）
        self.motion_data.motion_dataset.motion_data_weights = {}

        self.animation.animation.num_steps_to_use = AMP_NUM_STEPS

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

        self.events.add_base_mass.params["asset_cfg"].body_names = BASE_BODY_NAME
        self.events.reset_from_ref.params = {
            "animation": ANIMATION_TERM_NAME,
            "height_offset": 0.05,
        }

        # 起身任务不需要速度命令课程
        self.curriculum.lin_vel_cmd_levels = None
        self.curriculum.ang_vel_cmd_levels = None

        self.episode_length_s = 15.0  # 起身需要更长的 episode


@configclass
class T800AmpGetUpEnvCfg_PLAY(T800AmpGetUpEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 48
        self.scene.env_spacing = 2.5

        # 推理时不施加辅助力
        self.commands.force_command.force = 0.0

        self.animation.animation.random_initialize = False
        self.animation.animation.random_fetch = False
