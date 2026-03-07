"""
配置文件：存放所有超参数和环境配置
作用：统一管理参数，方便调试和实验
"""

#===================使用示例（终端输入）========================
# 环境：mapf_env
#=============================训练选择=========================
# BFS（无相对导航） + 硬规则（无GRU）的操作方式：
# 配置设置： 
#           self.GUIDANCE_ENABLE = self.NAV_MODE == "BFS"      # 选择BFS导航模式
#           self.RULE_STAGNATION = True                        # 强规则——停滞惩罚
#           self.RULE_OSCILLATION = True                       # 强规则——振荡惩罚
#           self.USE_GRU = False                               # 是否使用记忆网络 GRU 处理时间相关性
#                                        
# 终端输入：
#           export MAPF_NAV_MODE=BFS;python /home/yhm/easy_rl_study/MAPF/train.py 
# 
# 相对导航（无BFS） + GRU（无硬规则）的操作方式：   
# 配置设置：
#           self.GUIDANCE_ENABLE = self.NAV_MODE == "RELATIVE" # 选择RELATIVE导航模式
#           self.RULE_STAGNATION = False                       # 强规则——停滞惩罚
#           self.RULE_OSCILLATION = False                      # 强规则——振荡惩罚
#           self.USE_GRU = True                                # 是否使用记忆网络 GRU 处理时间相关性
# 终端输入：    
#          export MAPF_NAV_MODE=RELATIVE;python /home/yhm/easy_rl_study/MAPF/train.py

#=============================评估选择=========================
# 用BFS导航模式评估模型，并生成视频           
# export MAPF_NAV_MODE=BFS;python /home/yhm/easy_rl_study/MAPF/evaluate.py                        
# 用相对导航模式评估模型，并生成视频
# export MAPF_NAV_MODE=RELATIVE;python /home/yhm/easy_rl_study/MAPF/evaluate.py

#=============================画图选择=========================
# 用BFS导航模式画训练曲线           
# export MAPF_NAV_MODE=BFS;python /home/yhm/easy_rl_study/MAPF/plot_curve.py                        
# 用相对导航模式画训练曲线
# export MAPF_NAV_MODE=RELATIVE;python /home/yhm/easy_rl_study/MAPF/plot_curve.py

import os
class Config:
    """全局配置类"""
    def __init__(self):
        #=========================导航模式===========================
        # 默认模式——NAV_MODE: "BFS"(强先验对照) / "RELATIVE"(仅相对目标向量)
        self.NAV_MODE = os.environ.get("MAPF_NAV_MODE", "RELATIVE").upper()

        #=========================环境配置===========================
        self.MAP_SIZE = 30              #30
        self.NUM_OBSTACLES = 180        #180
        self.MAP_TYPE = "DYNAMIC_RANDOM"  # STATIC_RANDOM / DYNAMIC_RANDOM

        # 动态障碍参数（仅当 MAP_TYPE == "DYNAMIC_RANDOM" 生效）
        self.DYNAMIC_OBS_RATIO = 0.5            # 动态障碍物占比
        self.DYNAMIC_OBS_UPDATE_INTERVAL = 3    # 动态障碍物移动间隔（步数）
        self.DYNAMIC_OBS_MOVE_RADIUS = 1        # 动态障碍物移动半径（曼哈顿距离）
        self.DYNAMIC_OBS_MAX_RETRY = 10         # 动态障碍物移动最大重试次数（避免卡死）

        self.NUM_AGENTS = 10

        #=========================观测配置===========================
        self.VIEW_RANGE = 3  # 半径
        self.OBS_SIZE = (2 * self.VIEW_RANGE + 1) ** 2
        self.NUM_ACTIONS = 5

        #=========================动作配置===========================
        self.ACTION_TO_DELTA = {
            0: (0, 0),
            1: (0, -1),
            2: (0, 1),
            3: (-1, 0),
            4: (1, 0),
        }

        #=========================奖励配置===========================
        self.REWARD_GOAL = 20.0                 # 目标达成奖励
        self.REWARD_DISTANCE_SCALE = 0.05       # 距离缩放奖励
        self.REWARD_GUIDANCE = 0.02             # 导航信息奖励
        self.REWARD_COLLISION = -1.0            # 碰撞惩罚
        self.REWARD_STAY = -0.2                 # 停滞惩罚
        self.REWARD_STEP = -0.02                # 每步惩罚
        self.REWARD_OSCILLATION = -5.0          # 振荡惩罚  -5.0

        

        #=========================模块开关（消融实验）===========================
        # Guidance(导航方式选择："BFS"(全局信息) / "RELATIVE"(仅相对目标向量)）：由 NAV_MODE 派生
        self.GUIDANCE_ENABLE = self.NAV_MODE == "RELATIVE"       # "BFS"(全局信息) / "RELATIVE"(仅相对目标向量)
        self.GUIDANCE_USE_DISTMAP = self.GUIDANCE_ENABLE
        self.GUIDANCE_USE_ACTION = self.GUIDANCE_ENABLE
        self.GUIDANCE_USE_OBS = self.GUIDANCE_ENABLE
        self.GUIDANCE_USE_REWARD = self.GUIDANCE_ENABLE

        #=========================物理约束===========================
        self.RULE_COLLISION = True                          # 智能体之间的碰撞检测
        self.RULE_REACHED_AS_OBSTACLE = True               # 强规则——目标达成后视为障碍物

        #=====================硬规则开关（强规则硬解局部最优）===========================
        # Rules：非 RL 本质的干预默认关闭，可按需开启
        self.RULE_STAGNATION = False                        # 强规则——停滞惩罚
        self.RULE_OSCILLATION = False                       # 强规则——振荡惩罚

        self.OSC_MAX_CYCLE = 4                              # 振荡检测最大周期  
        self.OSC_HISTORY_LEN = 2 * self.OSC_MAX_CYCLE + 1   # 振荡检测历史长度
        self.OSC_BLOCK_STEPS = 4                            # 振荡检测阻断步数

        #=========================训练超参数===========================
        self.GAMMA = 0.99
        self.LAMBDA = 0.95
        self.CLIP_EPSILON = 0.2

        self.LEARNING_RATE = 3e-4
        self.BATCH_SIZE = 256
        self.EPOCHS_PER_UPDATE = 4

        # 序列训练参数
        self.TRAJ_LEN = 32  # 单次采样的时间长度
        self.ROLLOUT_STEPS = 2048  # 过渡期兼容，仍用 buffer size 计算 batch
        self.MAX_EPISODE_STEPS = 200

        # 训练流程参数
        self.NUM_EPISODES = 5000
        self.SAVE_INTERVAL = 100
        self.EVAL_INTERVAL = 50

        #=========================网络结构配置===========================
        self.HIDDEN_DIM = 128
        self.USE_GRU = True         # 是否使用记忆网络 GRU 处理时间相关性

        #=========================通信机制配置===========================
        self.USE_COMMUNICATION = True
        self.COMMUNICATION_TYPE = "event"              # event
        self.COMMUNICATION_TRIGGER = "conflict"       # conflict / congestion / similarity / hybrid
        self.COMMUNICATION_RADIUS = 5
        self.COMMUNICATION_MAX_NEIGHBORS = 4
        self.COMMUNICATION_CONGESTION_THRESHOLD = 3
        self.COMMUNICATION_SIMILARITY_THRESHOLD = 0.90
        self.COMMUNICATION_USE_ATTENTION = True
        self.COMMUNICATION_SEED = 42
        self.MESSAGE_DIM = 16

        #=========================路径配置===========================
        base_dir = "/home/yhm/easy_rl_study/MAPF"
        mode_tag = self.NAV_MODE.lower()
        self.MODEL_SAVE_PATH = os.path.join(base_dir, f"models_{mode_tag}")
        self.VIDEO_SAVE_PATH = os.path.join(base_dir, f"videos_{mode_tag}")
        self.LOG_SAVE_PATH = os.path.join(base_dir, f"logs_{mode_tag}")

        #=========================推理配置===========================
        self.RENDER_FPS = 10
        self.VIDEO_NAME = "marl_path_planning.mp4"

        #=========================可视化配置===========================
        self.COLOR_EMPTY = (255, 255, 255)
        self.COLOR_OBSTACLE = (50, 50, 50)
        self.COLOR_GOAL = (255, 215, 0)
        self.AGENT_COLORS = [
            (230, 25, 75),
            (60, 180, 75),
            (255, 225, 25),
            (0, 130, 200),
            (245, 130, 48),
            (145, 30, 180),
            (70, 240, 240),
            (240, 50, 230),
            (210, 245, 60),
            (250, 190, 212),
            (0, 128, 128),
            (220, 190, 255),
            (170, 110, 40),
            (255, 250, 200),
            (128, 0, 0),
            (170, 255, 195),
            (128, 128, 0),
            (255, 215, 180),
            (0, 0, 128),
            (128, 128, 128),
        ]

        #=========================派生计算===========================
        self._derive_obs_dim()
        self._ensure_dirs()

    def _derive_obs_dim(self):
        guidance_dim = self.NUM_ACTIONS if self.GUIDANCE_USE_OBS else 0
        self.BASE_OBS_DIM = 4 + self.OBS_SIZE + guidance_dim
        comm_dim = self.MESSAGE_DIM if self.USE_COMMUNICATION else 0
        self.OBS_DIM = self.BASE_OBS_DIM + comm_dim

    def _ensure_dirs(self):
        os.makedirs(self.MODEL_SAVE_PATH, exist_ok=True)
        os.makedirs(self.LOG_SAVE_PATH, exist_ok=True)
        os.makedirs(self.VIDEO_SAVE_PATH, exist_ok=True)


config = Config()