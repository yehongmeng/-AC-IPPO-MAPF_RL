"""
配置文件：存放所有超参数和环境配置
作用：统一管理参数，方便调试和实验
"""
class Config:
    """全局配置类"""
    #=========================环境配置===========================

    MAP_SIZE = 30  # 地图大小
    NUM_OBSTACLES = 180  # 障碍物数量       180
    # 地图类型：STATIC_RANDOM（静态随机障碍）/ DYNAMIC_RANDOM（动态随机障碍）
    MAP_TYPE = "STATIC_RANDOM"

    # 动态障碍参数（仅当 MAP_TYPE == "DYNAMIC_RANDOM" 生效）
    DYNAMIC_OBS_RATIO = 0.6            # 障碍物中作为动态障碍的比例（0~1）      0.3
    DYNAMIC_OBS_UPDATE_INTERVAL = 3    # 每隔多少 step 更新一次动态障碍         5
    DYNAMIC_OBS_MOVE_RADIUS = 2        # 单次移动的最大曼哈顿半径（随机游走）    1
    DYNAMIC_OBS_MAX_RETRY = 10         # 为每个障碍尝试寻找新位置的最大重试次数  10

    NUM_AGENTS = 10  # 智能体数量

    #=========================观测配置===========================

    VIEW_RANGE = 3  # 智能体视野范围（半径）:周围3格——7*7的视野
    OBS_SIZE = (2 * VIEW_RANGE + 1) ** 2  #局部地图展平后的维度：7*7=49
    OBS_DIM = 4 + OBS_SIZE + 5  #总观测维度：58

    #=========================动作配置=========================== 
    NUM_ACTIONS = 5  # 动作数量：上、下、左、右、停止

    # 动作到位置变化的映射
    ACTION_TO_DELTA = {
        0:(0,0),    # stay:原地不动
        1:(0,-1),   # up:y减1
        2:(0,1),    # down:y加1
        3:(-1,0),   # left:x减1
        4:(1,0)     # right:x加1
    }

    #=========================奖励配置===========================
    REWARD_GOAL = 20.0              # 到达目标奖励
    REWARD_DISTANCE_SCALE = 0.05    # 距离改善的奖励系数——策略对欧氏距离的在乎程度
    REWARD_GUIDANCE = 0.02       # 0.5     # 指导奖励：当智能体朝目标方向移动时给予的奖励,诱导智能体遵循导航BFS
    REWARD_COLLISION = -1.0         # 碰撞惩罚
    REWARD_STAY = -0.2             # 原地不动惩罚
    REWARD_STEP = -0.02             # 每步惩罚
    REWARD_OSCILLATION = -5.0       # 振荡惩罚（检测到往返循环时）

    OSC_MAX_CYCLE = 4               # 振荡检测的最大循环步数（禁止最大以OSC_MAX_CYCLE为一个循环进行振荡）
    OSC_HISTORY_LEN = 2 * OSC_MAX_CYCLE + 1  # 轨迹历史长度上限，用于振荡检测   A->B->C->D->E->D->C->B->A
    OSC_BLOCK_STEPS = 4             # 振荡后禁行持续的步数

    #=========================模块开关（消融实验）===========================
    # 引导相关  Guidance
    GUIDANCE_ENABLE = True             # 总开关：是否启用 BFS 引导模块
    GUIDANCE_USE_DISTMAP = True        # 是否预计算 BFS 距离场（_compute_heuristic_maps）
    GUIDANCE_USE_ACTION = True         # 是否计算 guidance action（_get_guidance_action）
    GUIDANCE_USE_OBS = True            # 是否把 guidance one-hot 写入观测（禁用时写入全零，保持维度一致）
    GUIDANCE_USE_REWARD = True         # 是否给 guidance 奖励

    # 规则/避让相关 Rules
    RULE_COLLISION = True              # 是否启用碰撞检测（顶点、交换、级联）
    RULE_STAGNATION = True             # 是否启用滞留惩罚计数器
    RULE_OSCILLATION = True            # 是否启用振荡检测与禁行（position history + osc_blocks）
    RULE_REACHED_AS_OBSTACLE = True    # 已到达的智能体是否视为硬障碍

    #=========================训练超参数===========================
    # PPO算法相关参数
    GAMMA = 0.99                # 折扣因子——未来奖励的重要性
    LAMBDA = 0.95               # GAE参数——优势函数的偏差-方差权衡
    CLIP_EPSILON = 0.2          # PPO裁剪参数（范围）——防止策略更新过大

    # 网络训练参数
    LEARNING_RATE = 3e-4       # 学习率
    BATCH_SIZE = 256             # 每次更新的batch大小，每次更新参数时，用多少步的数据
    EPOCHS_PER_UPDATE = 4     # 每次收集数据后，更新网络的轮数（每收集完一个rollout，把这个rollout的数据
                                # 拿来更新网络多少次）

    # 经验收集参数
    ROLLOUT_STEPS = 2048        # 每次收集多少步经验（单步经验）（所有agent总和）；rollout——交互过程
    MAX_EPISODE_STEPS = 200     # 每个episode的最大步数  200

    # 训练流程参数
    NUM_EPISODES = 5000      # 总训练回合数
    SAVE_INTERVAL = 100     # 每100回合保存一次模型
    EVAL_INTERVAL = 50      # 每50回合评估一次模型

    #=========================网络结构配置===========================
    HIDDEN_DIM = 128          # 隐藏层维度

    #=========================路径配置===========================
    MODEL_SAVE_PATH = "/home/yhm/easy_rl_study/MAPF/models"     # 模型保存路径
    VIDEO_SAVE_PATH = "/home/yhm/easy_rl_study/MAPF/videos"     # 视频保存路径
    LOG_SAVE_PATH = "/home/yhm/easy_rl_study/MAPF/logs"         # 日志保存路径

    #=========================推理配置===========================
    RENDER_FPS = 10            # 视频帧率：每秒10帧
    VIDEO_NAME = "marl_path_planning.mp4"  # 保存视频的文件名

    #=========================可视化配置===========================
    # 地图元素的颜色（RGB）
    COLOR_EMPTY = (255,255,255)     # 空地：白色
    COLOR_OBSTACLE = (50,50,50)    # 障碍物：深灰色
    COLOR_GOAL = (255,215,0)        # 目标点：金色

    # 经过优化的 20 个高区分度颜色 (RGB 格式)
    AGENT_COLORS = [
        (230, 25, 75),   # 1. Red (红)
        (60, 180, 75),   # 2. Green (绿)
        (255, 225, 25),  # 3. Yellow (黄)
        (0, 130, 200),   # 4. Blue (蓝)
        (245, 130, 48),  # 5. Orange (橙)
        (145, 30, 180),  # 6. Purple (紫)
        (70, 240, 240),  # 7. Cyan (青)
        (240, 50, 230),  # 8. Magenta (品红)
        (210, 245, 60),  # 9. Lime (青柠)
        (250, 190, 212), # 10. Pink (粉红)
        (0, 128, 128),   # 11. Teal (海蓝)
        (220, 190, 255), # 12. Lavender (淡紫)
        (170, 110, 40),  # 13. Brown (褐)
        (255, 250, 200), # 14. Beige (米色)
        (128, 0, 0),     # 15. Maroon (栗色)
        (170, 255, 195), # 16. Mint (薄荷)
        (128, 128, 0),   # 17. Olive (橄榄)
        (255, 215, 180), # 18. Apricot (杏黄)
        (0, 0, 128),     # 19. Navy (海军蓝)
        (128, 128, 128)  # 20. Grey (灰)
    ]

    #创建全局配置实例，方便其他文件导入使用


config = Config()