import gymnasium as gym

from . import agents
from legged_lab.envs import ManagerBasedAmpEnv

# 行走任务
gym.register(
    id="LeggedLab-Isaac-AMP-T800-v0",
    entry_point="legged_lab.envs:ManagerBasedAmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.t800_amp_env_cfg:T800AmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:T800RslRlOnPolicyRunnerAmpCfg",
    },
)

gym.register(
    id="LeggedLab-Isaac-AMP-T800-Play-v0",
    entry_point="legged_lab.envs:ManagerBasedAmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.t800_amp_env_cfg:T800AmpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:T800RslRlOnPolicyRunnerAmpCfg",
    },
)

# 起身任务
gym.register(
    id="LeggedLab-Isaac-AMP-T800-GET-UP-v0",
    entry_point="legged_lab.envs:ManagerBasedAmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.t800_amp_get_up_env_cfg:T800AmpGetUpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_get_up_cfg:T800RslRlOnPolicyRunnerAmpGetUpCfg",
    },
)

gym.register(
    id="LeggedLab-Isaac-AMP-T800-GET-UP-Play-v0",
    entry_point="legged_lab.envs:ManagerBasedAmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.t800_amp_get_up_env_cfg:T800AmpGetUpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_get_up_cfg:T800RslRlOnPolicyRunnerAmpGetUpCfg",
    },
)
