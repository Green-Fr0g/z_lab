# z_lab

## 项目概览

`z_lab` 是基于 Isaac Lab 3.0.0 的人形机器人强化学习项目，支持 Unitree G1（29 和 23 自由度）以及 DR02。任务覆盖速度跟踪、对抗式动作模仿、全身动作跟踪和基于世界模型的策略训练。

| 任务 | 用途 | 代表性任务 ID |
| --- | --- | --- |
| Velocity | 跟踪机身速度指令 | `ZLab-Velocity-Unitree-G1` |
| DreamWaQ | 用本体观测历史估计速度和环境特征，在复杂地形上训练步态 | `ZLab-DreamWaQ-Unitree-G1` |
| AMP | 用参考动作约束行走风格 | `ZLab-AMP-Unitree-G1` |
| Mimic | 跟踪全身参考动作 | `ZLab-Mimic-Unitree-G1` |
| SSR | 使用深度图、落足引导和地形专用 AMP 训练跨地形策略 | `ZLab-SSR-Unitree-G1-23DOF` |
| SuperAMP | 结合 AMP 的速度跟踪策略训练 | `ZLab-SuperAMP-GenCoord-G1-23DOF` |
| SuperMimic | 联合训练可微世界模型和多编码器策略 | `ZLab-SuperMimic-GenCoord-G1` |

运行 `./z_lab.sh -l --show_presets` 查看完整任务 ID 和物理后端预设。

## 版本与安装

项目使用 Python **3.12** 和 Isaac Lab **3.0.0**。安装 uv 和 Git LFS 后，在仓库根目录运行以下命令。 [uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/) · [Git LFS](https://git-lfs.com/)

```bash
./z_lab.sh -i
```

脚本拉取 Git LFS 资产，创建 `.venv`，并按 `uv.lock` 安装 Isaac Lab、本地可编辑的 RSL-RL（含 AMP-PPO）和 SuperMimic，以及浏览器可视化所需的 Viser。Isaac Lab 从官方 Python 包安装。直接使用 `uv run` 或 `z_lab.sh` 即可进入项目环境。

已有项目环境时，可用 `./z_lab.sh --install-rsl-rl` 单独重装本地 RSL-RL。

### 资产转换依赖（Kitless）

项目的 `importers` extra 对应 `isaaclab[importers]==3.0.0`，提供 URDF 和 MuJoCo MJCF 的独立导入器。运行转换示例时，`uv run --extra importers` 会按需安装该依赖。转换可以在未安装 Isaac Sim 或未启动 Kit 的环境中运行。[转换教程](#在-kitless-环境中将-urdf-或-mjcf-转换为-usd)

### 选择物理后端

默认后端是 Newton/MJWarp，可直接运行无界面仿真。也可以根据任务的预设选择 Isaac Sim PhysX 或 OvPhysX，并通过相应的 extra 安装运行时。

```bash
# Newton/MJWarp
uv run isaaclab zero_agent --task ZLab-Velocity-Unitree-G1 --num_envs 4 --max_steps 100 --viz none

# Isaac Sim PhysX，使用 Kit 窗口
uv run --extra isaacsim isaaclab zero_agent --task ZLab-Velocity-Unitree-G1 --num_envs 4 --max_steps 100 --viz kit physics=isaacsim_physx

# OvPhysX，无界面
uv run --extra ovphysx isaaclab zero_agent --task ZLab-Velocity-Unitree-G1 --num_envs 4 --max_steps 100 --viz none physics=ovphysx
```

## 训练与播放

### Velocity、DreamWaQ、AMP 和 Mimic

这四类任务使用 RSL-RL。`./z_lab.sh -t` 和 `./z_lab.sh -p` 分别调用 Isaac Lab 的训练和播放入口。播放默认使用 Newton GL，可通过 `--viz` 选择其他可视化方式。

```bash
# 训练速度跟踪策略并播放最近的检查点
./z_lab.sh -t --task ZLab-Velocity-Unitree-G1 --viz none
./z_lab.sh -p --task ZLab-Velocity-Unitree-G1 --checkpoint latest

# 训练 DreamWaQ，不需要 AMP 动作数据。另支持 ZLab-DreamWaQ-Unitree-G1-23DOF 和 ZLab-DreamWaQ-DR02
./z_lab.sh -t --task ZLab-DreamWaQ-Unitree-G1 --viz none
./z_lab.sh -p --task ZLab-DreamWaQ-Unitree-G1 --checkpoint latest

# 使用任务自带的参考动作训练 AMP 或 Mimic
./z_lab.sh -t --task ZLab-AMP-Unitree-G1 --viz none
./z_lab.sh -t --task ZLab-Mimic-Unitree-G1 --viz none
```

AMP 的参考动作目录由 agent 配置中的 `amp_motion_files` 指定。Mimic 可以通过 `env.commands.motion.motion_file=/path/to/motion.npz` 指定参考动作。播放时也可将 `--checkpoint latest` 换成具体的检查点路径。

#### DreamWaQ 配置

在 [DreamWaQ 机型目录](src/z_lab/tasks/dreamwaq/config/) 中选择 `g1`、`g1_23dof` 或 `dr02`。以 G1 为例，在 [dreamwaq_env_cfg.py](src/z_lab/tasks/dreamwaq/config/g1/dreamwaq_env_cfg.py) 修改关节顺序、足底偏移和奖励权重，在 [agents/rsl_rl_ppo_cfg.py](src/z_lab/tasks/dreamwaq/config/g1/agents/rsl_rl_ppo_cfg.py) 修改网络、隐变量维度、KL 权重和 PPO 参数。三种机型共用 [DreamWaQ 观测配置](src/z_lab/tasks/dreamwaq/dreamwaq_env_cfg.py) 和 [locomotion 奖励函数](src/z_lab/tasks/locomotion/mdp/rewards.py)。

DreamWaQ 使用 Isaac Lab 自带的 Rough 地形，包含双向金字塔楼梯、随机方块、随机起伏和双向斜坡。每块地形为 8 m × 8 m，共 10 行 × 20 列。训练时按行走距离调节难度，速度课程独立更新。播放时保留地形并关闭课程。左右脚各有一个挂在足端 link 上的 RayCaster，扫描 15 cm × 9 cm 区域，间距为 3 cm。足底高度和两项抬脚奖励取各脚扫描范围内的最小离地高度。Critic 按机身、左脚、右脚顺序拼接地形采样，跌倒判定使用机身扫描的中心点。

| 观测组 | 输入内容 | G1 / DR02 | G1 23 自由度 |
| --- | --- | ---: | ---: |
| `policy` | 当前帧本体观测和指令 | 96 | 78 |
| `decoder_velocity` | 当前机身坐标系下的无噪声线速度 | 3 | 3 |
| `critic` | 机身、足部和关节状态，含 117 个机身和 48 个足端地形采样点 | 276 | 258 |

DreamWaQStorage 按时间步循环存储单帧 `policy`、`decoder_velocity` 和 `done`。配置项 `algorithm.encoder_replay_buffer_size` 以每个环境的控制步数为单位，默认保留两轮（48 步），至少容纳完整历史和一帧后继。编码器从有效时间点均匀有放回采样，按 `frame=5`、`strike=1` 从当前帧向前取 5 帧。遇到回合起点或环形覆盖导致历史不足时，重复同一回合内最早保留的帧。速度监督取当前帧，重建目标取同一回合的真实下一帧。PPO 和归一化统计只使用当前轮数据。

DreamWaQPPO 在同一批 rollout 上联合优化 PPO 和 VAE。训练、播放和部署时，Actor 都使用编码器估计的 3 维速度，`decoder_velocity` 仅用于训练时的速度监督。编码器输入形状为 `[B, 5, D]`。将当前帧 `policy`、速度估计和 16 维隐变量依次拼接后送入 Actor。训练时对隐变量采样，播放和部署时使用其均值。

播放时，检查点所在目录的 `exported/` 下会生成 `encoder.pt`、`policy.pt`、`encoder.onnx` 和 `policy.onnx`。如果生成了 `policy.onnx.data`，部署时需将它与 `policy.onnx` 放在同一目录。

### SSR

使用 G1 23 自由度的 `motion_data` 仓库生成 50 Hz AMP 数据，然后启动训练。上下楼动作共同存入 `stairs/`，由同一个判别器加载。

```bash
uv run --extra ssr python scripts/ssr/convert_motions.py /path/to/motion_data
uv run --extra ssr python scripts/ssr/train.py --viz none
uv run --extra ssr python scripts/ssr/play.py --checkpoint latest --num-steps 0 --viz none
```

训练脚本支持 `--num-envs`、`--max-iterations` 和 `--checkpoint /path/to/model_*.pt`。播放脚本可通过 `--export-dir` 指定导出目录，默认在检查点旁的 `exported/` 写入 `policy.pt` 和 `policy.onnx`。

两个文件都包含完整的推理策略。模型输入是 `[B, 390]` 本体历史、`[B, 1, 36, 36]` 深度图和 `[1, B, 256]` GRU 状态。部署端逐步传递返回的 GRU 状态，重置时清零，并按模型元数据将 23 维动作转换为关节位置目标。

### SuperMimic

SuperMimic 使用独立的训练和播放脚本。每种机器人都有 GenCoord 和 MaxCoord 任务。GenCoord 用根连杆和关节状态描述机器人，MaxCoord 用跟踪连杆的位姿和速度描述机器人。

```bash
# 训练世界模型和策略
uv run --extra supermimic python scripts/supermimic/train.py --task ZLab-SuperMimic-GenCoord-G1 --viz none

# 在浏览器中播放参考动作跟踪策略
uv run --extra supermimic --extra viser python scripts/supermimic/play.py --task ZLab-SuperMimic-GenCoord-G1 --checkpoint latest --viz viser
```

训练会保存 `model_<iteration>.pt` 和 `world_model.pt`。用 `--checkpoint` 加载完整检查点并继续训练，或用 `--world-model-checkpoint` 初始化世界模型并从第 0 轮训练新策略。两种参数均接受文件路径或 `latest`，每次训练选择其中一种。

播放默认使用 Motion encoder，播放当前参考片段，并显示蓝色参考动作影子和橙色单步世界模型预测。使用 `--task-encoder velocity` 可切换到速度控制，使用 `--velocity-command 0.3 0 0` 可指定固定的前向速度、侧向速度和偏航角速度。两种模式均可用 `--num-steps` 限制播放步数。

### SuperAMP

SuperAMP 提供 G1 23 自由度的 GenCoord 和 MaxCoord 速度跟踪任务。使用 `--extra superamp` 安装训练算法依赖，通过独立脚本训练和播放：

```bash
# 训练策略
uv run --extra superamp python scripts/super_amp/train.py --task ZLab-SuperAMP-GenCoord-G1-23DOF --viz none

# 播放最近的检查点
uv run --extra superamp python scripts/super_amp/play.py --task ZLab-SuperAMP-GenCoord-G1-23DOF --checkpoint latest --viz none
```

MaxCoord 任务 ID 为 `ZLab-SuperAMP-MaxCoord-G1-23DOF`。训练和播放脚本还支持通过 `--checkpoint` 指定检查点，以及用 `--num_envs` 调整环境数量。

### 多 GPU、基准测试和日志

```bash
# 使用 RSL-RL 在两张 GPU 上训练
uv run isaaclab train_multigpu --rl_library rsl_rl --task ZLab-Velocity-Unitree-G1 --num_gpus 2

# 测量仿真吞吐和训练耗时
uv run isaaclab benchmark runtime --task ZLab-Velocity-Unitree-G1 --num_envs 16 --num_steps 1000
uv run isaaclab benchmark training --rl_library rsl_rl --task ZLab-Velocity-Unitree-G1 --max_iterations 10

# 查看训练曲线
uv run tensorboard --logdir logs
```

## 项目结构

任务代码位于 `src/z_lab/tasks`。locomotion 任务的公共环境配置在 `locomotion_env_cfg.py` 中，公共 MDP 项位于 `mdp` 目录。三个机器人分别拥有独立的环境注册、机器人场景和 RSL-RL 配置：

```text
.
├── assets/
│   ├── models/{g1,g1_23,dr02}/
│   └── motions/
│       ├── amp/{g1,g1_23,dr02}/
│       ├── config/
│       └── motion_tracking/{g1,g1_23,dr02}/
└── src/
    ├── algorithms/{rsl_rl,superamp,supermimic}/
    └── z_lab/
        ├── assets/robots/{g1.py,g1_23.py,dr02.py}
        └── tasks/locomotion/
            ├── locomotion_env_cfg.py
            ├── mdp/
            └── config/{g1,g1_23dof,dr02}/
```

AMP 任务和机器人专用配置位于 `src/z_lab/tasks/amp/config/{g1,g1_23,dr02}`。生成的 AMP 参考动作 NPZ 保存在各机器人的配置目录下（`src/z_lab/tasks/amp/config/<机器人>/motion/`），由 Git 忽略。Mimic 优先读取本机的 `src/z_lab/tasks/mimic/config/<机器人>/motion/dance.npz`，该文件由 Git 忽略。未提供本机副本时，使用 `assets/motions/motion_tracking/<机器人>/dance.npz`。AMP 任务默认使用 `newton_mjwarp`，训练时可通过 `physics=<预设名称>` 选择其他已注册物理后端。

新增机器人时，在 `src/z_lab/assets/robots` 增加对应的资产配置，并在 `src/z_lab/tasks/locomotion/config` 下增加独立的机器人配置包。机器人自己的关节名称、动作顺序和奖励权重应在该机器人的配置范围内设置；公共 locomotion 配置只保存通用环境逻辑。

## 项目资产

项目自有的 USD 和动作数据统一放在仓库根目录的 `assets/`。资产模块提供了一个在 editable checkout 和安装后的 wheel 中都有效的路径。

```python
from z_lab.assets import Z_LAB_ASSETS_DIR

robot_usd_path = Z_LAB_ASSETS_DIR / "models" / "g1" / "g1_29dof_rev_1_0.usd"
```

需要传入字符串的配置字段应使用 `str(robot_usd_path)`。项目的 `.gitattributes` 已为 USD 等大文件配置 Git LFS；添加大型二进制资产前请先安装 Git LFS。

### 在 Kitless 环境中将 URDF 或 MJCF 转换为 USD

在项目根目录运行脚本。`--out_dir` 指定输出目录，`--urdf_dir` 和 `--xml_dir` 可以单独使用，也可以一起传入。输入路径可以是单个文件或目录，目录会递归查找模型。扫描 XML 目录时，脚本会跳过 ROS 的 `package.ros1.xml`、`package.ros2.xml` 等根元素并非 `<mujoco>` 的文件。

```bash
zoo=/home/zhang/code/deploy/rl_sar/src/rl_sar_zoo

# 批量转换 G1 的 MuJoCo MJCF 文件
uv run --extra importers python scripts/convert_to_usd.py \
  --xml_dir "$zoo/g1_description/mjcf" --out_dir outputs/usd

# 转换引用 package:// 网格的 Go2 URDF
uv run --extra importers python scripts/convert_to_usd.py \
  --urdf_dir "$zoo/go2_description/urdf/go2_description.urdf" --out_dir outputs/usd
```

保持模型目录结构。Isaac Lab 导入器会沿 URDF 的上级目录查找 `package://` 引用的网格，因此 `rl_sar_zoo` 的 Go2 可以直接转换。MJCF 的网格、纹理和 `<include>` 文件按原相对路径读取，物理场景设置由 Isaac Lab 任务提供。

脚本会打印生成的 `.usda` 入口路径，重复转换时输出目录可能带编号。接入任务时，将生成的资产子目录连同 `payloads/` 等引用文件一起移入 `assets/models/`，再把入口路径填入对应机器人配置的 `UsdFileCfg.usd_path`。[Isaac Lab 资产导入文档](https://isaac-sim.github.io/IsaacLab/main/source/how-to/import_new_asset.html)

## 致谢

感谢以下开源项目：

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- [SuperMimic](https://github.com/HybridRobotics/supermimic)
- [mjlab](https://github.com/mujocolab/mjlab)
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)
- [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)
- [robot_lab](https://github.com/fan-ziqi/robot_lab)
- [AMP_mjlab](https://github.com/ccrpRepo/AMP_mjlab)
- [Newton](https://github.com/newton-physics/newton)
- [Viser](https://github.com/viser-project/viser)
