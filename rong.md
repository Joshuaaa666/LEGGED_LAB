# T800 适配 legged_lab 操作手册

## 启动容器

```bash
cd /home/joshua/桌面/legged_lab/docker
docker compose -f docker-compose.yaml up -d
```

---

## 已完成的适配工作

### 新增文件

| 文件 | 说明 |
|------|------|
| `source/legged_lab/legged_lab/assets/t800.py` | T800 机器人定义（URDF 加载、25 个关节、执行器参数） |
| `source/legged_lab/legged_lab/tasks/locomotion/amp/config/t800/t800_amp_env_cfg.py` | T800 AMP 行走环境配置 |
| `source/legged_lab/legged_lab/tasks/locomotion/amp/config/t800/t800_amp_get_up_env_cfg.py` | T800 AMP 起身环境配置 |
| `source/legged_lab/legged_lab/tasks/locomotion/amp/config/t800/agents/rsl_rl_ppo_cfg.py` | 行走 PPO-AMP 超参数 |
| `source/legged_lab/legged_lab/tasks/locomotion/amp/config/t800/agents/rsl_rl_ppo_get_up_cfg.py` | 起身 PPO-AMP 超参数 |
| `source/legged_lab/legged_lab/tasks/locomotion/amp/config/t800/__init__.py` | 注册 gym 任务（行走+起身） |
| `source/legged_lab/legged_lab/tasks/locomotion/amp/config/t800/agents/__init__.py` | agents 包 |
| `scripts/tools/retarget/npz_to_lab_t800.py` | 动作数据转换脚本 |
| `source/legged_lab/legged_lab/data/Robots/t800/` | T800 URDF + mesh（从原工作区复制） |

### 注册的训练任务

| 任务 ID | 说明 |
|---------|------|
| `LeggedLab-Isaac-AMP-T800-v0` | 行走训练 |
| `LeggedLab-Isaac-AMP-T800-Play-v0` | 行走推理 |
| `LeggedLab-Isaac-AMP-T800-GET-UP-v0` | 起身训练 |
| `LeggedLab-Isaac-AMP-T800-GET-UP-Play-v0` | 起身推理 |

### 关键参数说明

**AMP 判别器追踪的 6 个关键 body 点**（定义在 `t800_amp_env_cfg.py`）：
```
LINK_ANKLE_ROLL_L / R    ← 踝关节
LINK_WRIST_END_L / R     ← 腕端
LINK_SHOULDER_ROLL_L / R ← 肩关节
```

**T800 关节顺序**（25 个，`T800_SDK_JOINT_NAMES`）：
```
J00_HIP_PITCH_L  J01_HIP_ROLL_L   J02_HIP_YAW_L
J03_KNEE_PITCH_L J04_ANKLE_PITCH_L J05_ANKLE_ROLL_L
J06_HIP_PITCH_R  J07_HIP_ROLL_R   J08_HIP_YAW_R
J09_KNEE_PITCH_R J10_ANKLE_PITCH_R J11_ANKLE_ROLL_R
J12_TORSO_YAW
J13~J17  左臂（SHOULDER_PITCH/ROLL/YAW, ELBOW_PITCH/YAW）
J20~J24  右臂（SHOULDER_PITCH/ROLL/YAW, ELBOW_PITCH/YAW）
J27_HEAD_PITCH  J28_HEAD_YAW
```

---

## 使用流程

### 第一步：转换动作数据（npz → pkl）

原工作区的 `.npz` 文件需要转换成 legged_lab 的 `.pkl` 格式。

```bash
cd /home/joshua/桌面/legged_lab

# 转换单个文件
python scripts/tools/retarget/npz_to_lab_t800.py \
    --input "/home/joshua/桌面/whole_body_tracking_engineai 官方代码修改后的517 V0/data/victory_50hz.npz" \
    --output source/legged_lab/legged_lab/data/MotionData/t800/amp/victory \
    --loop wrap

# 可用的原始动作文件
# data/victory_50hz.npz
# data/kick_Turn_50hz.npz
# data/urkl_fight.npz
# data/dance1_subject1.npz
```

转换后的 `.pkl` 文件放在：
```
source/legged_lab/legged_lab/data/MotionData/t800/amp/
```

### 第二步：注册动作文件名

编辑 `source/legged_lab/legged_lab/tasks/locomotion/amp/config/t800/t800_amp_env_cfg.py`，
在 `__post_init__` 中填写 `motion_data_weights`（key 为文件名，不带 `.pkl` 后缀）：

```python
self.motion_data.motion_dataset.motion_data_weights = {
    "victory": 1.0,
    "kick_Turn_50hz": 1.0,
    # 添加更多动作...
}
```

### 第三步：训练

```bash
cd /home/joshua/桌面/legged_lab

python scripts/rsl_rl/train.py \
    --task LeggedLab-Isaac-AMP-T800-v0 \
    --headless \
    --max_iterations 50000
```

多 GPU 训练（指定 GPU ID）：
```bash
python scripts/rsl_rl/train.py \
    --task LeggedLab-Isaac-AMP-T800-v0 \
    --headless \
    --max_iterations 50000 \
    --device cuda:0 agent.device=cuda:0
```

### 第四步：推理/展示

```bash
python scripts/rsl_rl/play.py \
    --task LeggedLab-Isaac-AMP-T800-Play-v0 \
    --num_envs 48 \
    --checkpoint logs/rsl_rl/t800_amp/RUN_NAME/model_XXXX.pt
```

录制视频：
```bash
python scripts/rsl_rl/play.py \
    --task LeggedLab-Isaac-AMP-T800-Play-v0 \
    --headless \
    --num_envs 48 \
    --video \
    --checkpoint logs/rsl_rl/t800_amp/RUN_NAME/model_XXXX.pt
```

---

## 起身策略（Get-Up）训练

### G1 起身策略的核心机制（T800 完全沿用）

起身训练和行走训练的根本区别：

| 维度 | 行走任务 | 起身任务 |
|------|---------|---------|
| 终止条件 | 倒地就终止 | **只有超时才终止**，允许倒地 |
| 速度命令 | `UniformVelocityCommand` | **`ForceCommand`**（向上辅助力） |
| 奖励激活条件 | 全程有效 | 任务奖励只在 `base_height > 0.65m` 时激活 |
| 训练迭代数 | 50000 | **500000**（10 倍） |
| 学习率 | 1e-4 | **1e-3**（10 倍） |
| 风格奖励权重 | 5.0 | **50.0**（10 倍） |
| AMP 历史帧数 | 4 | **10**（起身动作跨度更长） |
| episode 长度 | 10s | **15s** |

**辅助力课程（Curriculum）**：
- 训练初期给机器人施加 200N 向上的辅助力，帮助它探索站起来的状态
- 当 `target_base_height` 奖励足够高时，`force_level` 课程自动将辅助力每次减少 10N
- 辅助力最终降到 0，机器人完全依靠自身完成起身

**两阶段奖励设计**：
- **Phase 1-2（倒地/翻身）**：AMP 判别器的风格奖励驱动，模仿参考起身动作
- **Phase 3（站立后）**：`base_height > 0.65m` 时激活站立奖励（稳定站姿、目标高度 0.80m、关节归位）

### 起身动作数据准备

起身需要专门的"倒地→起身"动作片段（区别于行走数据）。

**方案一：使用你已有的起身动作 .npz 文件**
```bash
python scripts/tools/retarget/npz_to_lab_t800.py \
    --input /path/to/get_up_motion.npz \
    --output source/legged_lab/legged_lab/data/MotionData/t800/get_up/get_up_clip1 \
    --loop clamp   # 起身动作用 clamp，不循环
```

**方案二：参考 G1 的数据来源**
G1 使用了 AMASS 数据集中的 `fallAndGetUp` 系列动作，经过 GMR 重定向到 G1 骨架。
T800 可以用相同流程：AMASS 原始数据 → GMR 重定向到 T800 → 转换为 .pkl。

**数据放置路径**：
```
source/legged_lab/legged_lab/data/MotionData/t800/get_up/
├── get_up_clip1.pkl
├── get_up_clip2.pkl
└── ...
```

### 注册动作文件名

编辑 `t800_amp_get_up_env_cfg.py` 中的 `motion_data_weights`：
```python
self.motion_data.motion_dataset.motion_data_weights = {
    "get_up_clip1": 1.0,
    "get_up_clip2": 1.0,
    # weight=0.0 表示暂时禁用该片段（用于调试）
}
```

### 训练命令

```bash
cd /home/joshua/桌面/legged_lab

python scripts/rsl_rl/train.py \
    --task LeggedLab-Isaac-AMP-T800-GET-UP-v0 \
    --headless \
    --max_iterations 500000
```

### 推理/展示

```bash
python scripts/rsl_rl/play.py \
    --task LeggedLab-Isaac-AMP-T800-GET-UP-Play-v0 \
    --num_envs 48 \
    --checkpoint logs/rsl_rl/t800_amp_get_up/RUN_NAME/model_XXXX.pt
```

---

## 动作数据格式说明

legged_lab 的 `.pkl` 文件是 `pickle.dump` 的字典，包含：

| 字段 | 形状 | 说明 |
|------|------|------|
| `fps` | `int` | 帧率（通常 50） |
| `root_pos` | `(N, 3)` | 根节点世界坐标 |
| `root_rot` | `(N, 4)` | 根节点四元数，格式 **(w, x, y, z)** |
| `dof_pos` | `(N, 25)` | 关节角度，T800_SDK_JOINT_NAMES 顺序 |
| `loop_mode` | `int` | 0=clamp，1=wrap |
| `key_body_pos` | `(N, 6, 3)` | 6 个关键 body 的世界坐标 |

---

## 常见问题

**Q: 动作数据目录为空时无法启动训练**
在 `motion_data_weights` 里至少填写一个已转换的文件名，否则 `MotionDataManager` 会报错。

**Q: URDF 加载失败（mesh 路径找不到）**
URDF 里的 mesh 路径是相对路径，需要确保 `data/Robots/t800/urdf/serial_t800.urdf` 
和 `data/Robots/t800/meshes/` 在同一目录结构下（已正确复制）。

**Q: 关节数量不匹配**
T800 有 25 个控制关节（不含固定关节）。如果 `dof_pos` 列数不对，检查转换脚本中 `joint_pos` 字段的形状。
