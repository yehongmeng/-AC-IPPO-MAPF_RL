"""
环境实现：多智能体路径规划环境
功能：
1. 地图生成（障碍物、起点、终点）
2. 环境交互（reset, step）
3. 碰撞检测
4. 局部观测生成
"""

import numpy as np
from collections import deque
from config import config


class MARLPathfindingEnv:
    """多智能体路径规划环境类"""
    
    def __init__(self):
        """初始化环境"""
        # 地图配置
        self.map_size = config.MAP_SIZE
        self.num_agents = config.NUM_AGENTS
        self.num_obstacles = config.NUM_OBSTACLES
        self.view_range = config.VIEW_RANGE
        
        # 环境状态
        self.map = None              # 地图：numpy 数组 (MAP_SIZE, MAP_SIZE)
        self.agent_positions = None  # 所有 agent 当前位置：list of (x, y)
        self.prev_step_positions = None  # 上一轮 step 开始时的位置快照
        self.osc_blocks = None  # 记录振荡产生的临时禁行：blocked_pos + remaining_steps
        self.position_history = None  # 每个智能体的最近轨迹，用于检测循环振荡
        self.agent_goals = None      # 所有 agent 目标位置：list of (x, y)
        self.agent_reached = None    # 每个 agent 是否到达目标：list of bool
        self.map_type = config.MAP_TYPE  # 地图类型：STATIC_RANDOM / DYNAMIC_RANDOM
        self.dynamic_obstacles = []      # 动态障碍物坐标列表（仅动态地图使用）
        self.static_obstacles = set()    # 静态障碍物集合
        
        # 步数计数
        self.current_step = 0
        self.max_steps = config.MAX_EPISODE_STEPS   # 一个episode的最大步数
        
        # 初始化地图（在 reset 中会重新生成）
        self.reset()
    
    
    def reset(self):
        """
        重置环境，生成新地图
        返回：
            observations: list of numpy arrays, 每个 agent 的初始观测 [num_agents, obs_dim]
        """
        # 1. 创建空地图（0 表示空地）
        self.map = np.zeros((self.map_size, self.map_size), dtype=np.int32)
        
        # 2. 随机生成障碍物（1 表示障碍物）
        self._generate_obstacles()
        
        # 3. 随机生成每个 agent 的起点和终点
        self._generate_start_and_goals()

        #在初始化地图时，根据全局信息：地图+障碍物+起点+终点，预计算每个智能体的距离场（BFS）
        # 仅在引导开启且需要距离表时计算
        if config.GUIDANCE_ENABLE and config.GUIDANCE_USE_DISTMAP:
            self._compute_heuristic_maps()
        else:
            self.heuristic_maps = [None] * self.num_agents
        
        # 4. 初始化 agent 状态
        self.agent_reached = [False] * self.num_agents
        self.current_step = 0

        # === 新增：初始化滞留计数器 ===
        self.stagnation_counters = [0] * self.num_agents
        self.osc_blocks = [None] * self.num_agents  # {'blocked': (x, y), 'remaining': int}
        # 轨迹历史，长度由配置控制，用于检测 1~OSC_MAX_CYCLE 步振荡
        self.position_history = [deque(maxlen=config.OSC_HISTORY_LEN) for _ in range(self.num_agents)]
        for i in range(self.num_agents):
            self.position_history[i].append(self.agent_positions[i])
        
        # 5. 生成初始观测
        observations = self._get_observations()
        
        return observations
    
    
    def _generate_obstacles(self):
        """
        随机生成障碍物
        策略：在地图上随机选择位置放置障碍物
        """
        self.dynamic_obstacles = []
        self.static_obstacles = set()

        chosen = set()
        while len(chosen) < self.num_obstacles:
            x = np.random.randint(0, self.map_size)
            y = np.random.randint(0, self.map_size)
            if (x, y) in chosen:
                continue
            chosen.add((x, y))

        # 按比例拆分动态/静态障碍物（仅动态地图生效）
        dynamic_count = 0
        if self.map_type == "DYNAMIC_RANDOM":
            dynamic_count = int(self.num_obstacles * config.DYNAMIC_OBS_RATIO)
            dynamic_count = min(max(dynamic_count, 0), self.num_obstacles)
        static_count = self.num_obstacles - dynamic_count

        chosen_list = list(chosen)
        np.random.shuffle(chosen_list)
        static_cells = chosen_list[:static_count]
        dynamic_cells = chosen_list[static_count:static_count + dynamic_count]

        for x, y in static_cells:
            self.map[y, x] = 1
            self.static_obstacles.add((x, y))

        for x, y in dynamic_cells:
            self.map[y, x] = 1
            self.dynamic_obstacles.append((x, y))


    def _update_dynamic_obstacles(self):
        """动态障碍随机游走：不与智能体/起终点/静态障碍重叠。"""
        if self.map_type != "DYNAMIC_RANDOM":
            return
        if config.DYNAMIC_OBS_UPDATE_INTERVAL <= 0:
            return
        if self.current_step % config.DYNAMIC_OBS_UPDATE_INTERVAL != 0:
            return
        if not self.dynamic_obstacles:
            return

        move_radius = max(0, int(config.DYNAMIC_OBS_MOVE_RADIUS))
        max_retry = max(1, int(config.DYNAMIC_OBS_MAX_RETRY))

        # 基础阻塞：静态障碍 + 所有智能体 + 所有目标
        base_blocked = set(self.static_obstacles)
        base_blocked.update(self.agent_positions)
        base_blocked.update(self.agent_goals)

        old_dyn = list(self.dynamic_obstacles)
        # 清空旧的动态障碍占位（静态障碍仍保留）
        for x, y in old_dyn:
            self.map[y, x] = 0

        new_dyn = []
        occupied_new = set()

        for (ox, oy) in old_dyn:
            candidate = (ox, oy)  # 默认保持原位
            for _ in range(max_retry):
                dx = np.random.randint(-move_radius, move_radius + 1)
                dy = np.random.randint(-move_radius, move_radius + 1)
                nx, ny = ox + dx, oy + dy

                # 边界检查
                if nx < 0 or nx >= self.map_size or ny < 0 or ny >= self.map_size:
                    continue

                # 不能落在静态障碍、已占新位、智能体或目标上
                if (nx, ny) in base_blocked:
                    continue
                if (nx, ny) in occupied_new:
                    continue

                candidate = (nx, ny)
                break

            new_dyn.append(candidate)
            occupied_new.add(candidate)

        # 写回地图
        for x, y in new_dyn:
            self.map[y, x] = 1

        # 更新动态障碍记录
        self.dynamic_obstacles = new_dyn
    
    
    def _generate_start_and_goals(self):
        """
        为每个 agent 生成起点和终点
        约束：起点和终点不能在障碍物上，且不能重叠
        """
        self.agent_positions = []
        self.agent_goals = []
        
        # 获取所有空地的坐标
        free_cells = np.argwhere(self.map == 0)  # 获取map == 0的位置坐标
        
        # 随机打乱空地坐标
        np.random.shuffle(free_cells)
        
        # 为每个 agent 分配起点和终点
        for i in range(self.num_agents):
            # 起点：从空地中选择
            start_y, start_x = free_cells[i * 2]
            self.agent_positions.append((start_x, start_y))
            
            # 终点：从空地中选择（确保不与起点重叠）
            goal_y, goal_x = free_cells[i * 2 + 1]
            self.agent_goals.append((goal_x, goal_y))
            
        # 初始化上一轮位置快照为当前起点
        self.prev_step_positions = [pos for pos in self.agent_positions]
    
    
    def step(self, actions):
        """
        执行一步环境交互
        
        参数：
            actions: list of int, 每个 agent 的动作 [num_agents]
        
        返回：
            observations: list of numpy arrays, 新观测 [num_agents, obs_dim]
            rewards: list of float, 每个 agent 的奖励 [num_agents]
            dones: list of bool, 每个 agent 是否结束 [num_agents]
            info: dict, 额外信息（如碰撞次数）
        """
        self.current_step += 1

        # 动态障碍更新（若启用动态地图），在动作生效前更新地图
        self._update_dynamic_obstacles()
        
        # 记录旧位置（用于计算距离奖励）
        agent_old_positions = [pos for pos in self.agent_positions]
        
        # 1. 计算所有 agent 的新位置（先不实际移动）
        new_positions = self._compute_new_positions(actions)
        
        # 2. 碰撞检测：检测哪些 agent 会发生碰撞
        if config.RULE_COLLISION:
            collision_flags = self._detect_collisions(agent_old_positions,new_positions)
        else:
            collision_flags = [False] * self.num_agents


        # 2.5) 级联碰撞：被迫停下/已到达的人所在格子视为“墙”
        if config.RULE_COLLISION:
            has_new = True
            while has_new:
                has_new = False
                blocked = set()     # 被占据的位置集合
                for i in range(self.num_agents):
                    if self.agent_reached[i] or collision_flags[i]:
                        blocked.add(agent_old_positions[i])  # 把被迫停下/已到达的人的位置加入阻塞集合

                for i in range(self.num_agents):
                    if self.agent_reached[i] or collision_flags[i]:
                        continue            # 已到达或已标记碰撞的跳过
                    if new_positions[i] in blocked:     # 新位置被阻塞
                        collision_flags[i] = True
                        has_new = True        # 继续检查，可能引发连锁反应
        
        # 3. 执行移动：有碰撞的 agent 停在原地
        for i in range(self.num_agents):
            if not collision_flags[i] and not self.agent_reached[i]:
                self.agent_positions[i] = new_positions[i]
        
        # 4. 检查是否到达目标
        for i in range(self.num_agents):
            if not self.agent_reached[i]:
                if self.agent_positions[i] == self.agent_goals[i]:
                    self.agent_reached[i] = True

        # === 新增：更新滞留计数器 ===
        if config.RULE_STAGNATION:
            for i in range(self.num_agents):
                # 如果没有到达终点，且本轮位置没有变化
                if not self.agent_reached[i]:
                    # 修正：使用局部变量 agent_old_positions，而不是 self.prev_step_positions
                    if self.agent_positions[i] == agent_old_positions[i]:
                        self.stagnation_counters[i] += 1
                    else:
                        self.stagnation_counters[i] = 0  # 一旦移动，惩罚重置
                else:
                    self.stagnation_counters[i] = 0  # 到达目标后，不计数，惩罚重置
        else:
            self.stagnation_counters = [0] * self.num_agents

        # === 更新轨迹历史：用于下一步检测 1-4 步振荡 ===
        if config.RULE_OSCILLATION:
            for i in range(self.num_agents):
                # 检查这两个成员变量是否存在
                if self.position_history and self.position_history[i] is not None:
                    # 没执行一次step，就把当前位置加入轨迹历史
                    # deque会自动维护最大长度，满了会自动丢弃最早的元素，从而实现滚动效果
                    self.position_history[i].append(self.agent_positions[i])

        # === 振荡禁行剩余步数递减 ===
        if config.RULE_OSCILLATION and self.osc_blocks: #self.osc_blocks为真（不为空）时（self.osc_blocks是一个列表）
            for i in range(self.num_agents):
                blk = self.osc_blocks[i]
                if blk and blk['remaining'] > 0:
                    blk['remaining'] -= 1
                    if blk['remaining'] <= 0:
                        self.osc_blocks[i] = None
        
        # 5. 计算奖励
        rewards = self._compute_rewards(agent_old_positions, actions, collision_flags)
        
        # 6. 判断是否结束
        dones = self._check_done()
        
        # 7. 获取新观测
        observations = self._get_observations()
        
        # 8. 额外信息
        info = {
            'collision_count': sum(collision_flags),
            'agents_reached': sum(self.agent_reached),
            'step': self.current_step
        }
        
        # 记录上一时刻位置，供下一个 step 检测回头振荡
        self.prev_step_positions = agent_old_positions

        return observations, rewards, dones, info
    
    
    def _compute_new_positions(self, actions):
        """
        根据动作计算新位置（不考虑碰撞）
        
        参数：
            actions: list of int, 每个 agent 的动作
        
        返回：
            new_positions: list of (x, y), 每个 agent 的新位置
        """
        new_positions = []
        
        for i in range(self.num_agents):
            if self.agent_reached[i]:
                # 已到达目标的 agent 不再移动
                new_positions.append(self.agent_positions[i])
                continue
            
            # 获取当前位置
            x, y = self.agent_positions[i]
            
            # 获取动作对应的位置变化
            dx, dy = config.ACTION_TO_DELTA[actions[i]]
            new_x, new_y = x + dx, y + dy
            
            # 检查新位置是否合法（边界 + 障碍物）
            if config.RULE_OSCILLATION:
                # 振荡禁行：在剩余禁行步数内禁止走向 blocked_pos
                if self.osc_blocks and self.osc_blocks[i]:
                    blk = self.osc_blocks[i]
                    if blk['remaining'] > 0 and (new_x, new_y) == blk['blocked']:
                        new_positions.append((x, y))
                        continue

                # 振荡检测（长度 1-4 的回环）：模拟加入候选点，若末尾形成回文序列则拒绝
                if self.position_history and self.position_history[i] is not None:
                    temp_hist = list(self.position_history[i]) + [(new_x, new_y)]
                    reject = False
                    for k in range(1, config.OSC_MAX_CYCLE + 1):  # 1..OSC_MAX_CYCLE 步振荡
                        need_len = 2 * k + 1
                        if len(temp_hist) >= need_len:
                            window = temp_hist[-need_len:]
                            if window == window[::-1]:  # 回文表示往返振荡
                                reject = True
                                break
                    if reject:
                        new_positions.append((x, y))
                        continue

            if self._is_valid_position(new_x, new_y):
                new_positions.append((new_x, new_y))
            else:
                # 非法位置，停在原地
                new_positions.append((x, y))
        
        return new_positions
    
    
    def _is_valid_position(self, x, y):
        """
        检查新位置是否合法（在地图内 + 不是障碍物 + 不是其他 agent 占据的位置）
        
        参数：
            x, y: int, 位置坐标
        
        返回：
            bool: 是否合法
        """
        # 检查边界
        if x < 0 or x >= self.map_size or y < 0 or y >= self.map_size:
            return False
        
        # 检查是否是障碍物
        if self.map[y, x] == 1:
            return False
        
        #把到达目的地的智能体视为障碍物，不可穿过
        if config.RULE_REACHED_AS_OBSTACLE:
            for i in range(self.num_agents):
                if self.agent_reached[i]:
                    if self.agent_positions[i] == (x, y):
                        return False

        return True
    
    

    def _get_guidance_action(self, agent_id, current_pos):
        """
        查表获取最佳动作 (O(1) 复杂度)
        改进：
        1. 动态避障：避开已到达的智能体（视为墙）
        2. 缓解拥堵：倾向于选择没有人占据的格子
        """
        if not (config.GUIDANCE_ENABLE and config.GUIDANCE_USE_ACTION):
            return 0

        curr_x, curr_y = current_pos
        goal_pos = self.agent_goals[agent_id]
        
        if current_pos == goal_pos:
            return 0
        
        # 获取该智能体的BFS距离表
        if not (config.GUIDANCE_USE_DISTMAP and self.heuristic_maps and self.heuristic_maps[agent_id] is not None):
            return 0
        d_map = self.heuristic_maps[agent_id]
        
        # 获取所有已到达智能体的位置集合 (只有已到达的才是死障碍)
        reached_positions = set()
        if config.RULE_REACHED_AS_OBSTACLE:
            for i in range(self.num_agents):
                if self.agent_reached[i]:
                    reached_positions.add(self.agent_positions[i])
                
        # 获取当前所有智能体的位置 (用于软避障)
        all_positions = set(self.agent_positions)

        # 获取上一步的位置 (用于防止回头)
        prev_pos = self.prev_step_positions[agent_id] if hasattr(self, 'prev_step_positions') and self.prev_step_positions else None

        best_action = 0
        min_score = float('inf')    # 初始化为无穷大
        
        # 遍历所有可能动作，选择评分最低的动作
        for action, (dx, dy) in config.ACTION_TO_DELTA.items():
            if action == 0: continue
            
            next_x, next_y = curr_x + dx, curr_y + dy
            
            # 1. 基础检查：越界或撞墙
            if not (0 <= next_x < self.map_size and 0 <= next_y < self.map_size):
                continue
            if self.map[next_y, next_x] == 1:       # 障碍物
                continue
                
            # 2. 绝对避障：如果有“已到达”的智能体挡路，绝对不走这边
            if (next_x, next_y) in reached_positions:
                continue
                
            # 3. 获取到达终点的真实剩余步数
            dist = d_map[next_y, next_x]
            if dist == np.inf: # 不可达
                continue
                
            # 4. 软避障评分：Dist + 拥堵惩罚 + 回头惩罚
            penalty = 0.0
            
            # A. 拥堵惩罚：如果某格子被人占了（哪怕是还没到达的人），加一点惩罚分
            if (next_x, next_y) in all_positions:   # 如果下一步的位置被其他智能体占据
                penalty += 1000.0  # 相当于即使绕路2步，也比排队强
                
            # B. 回头惩罚：不要轻易回到上一步的位置 (防止 AB 振荡)
            if prev_pos and (next_x, next_y) == prev_pos:
                penalty += 1000.0  # 即使回头路近，也宁愿不回头
                
            score = dist + penalty
            
            # 5. 选择评分最低的动作
            if score < min_score:
                min_score = score   # 更新最低评分
                best_action = action # 更新最佳动作
                    
        return best_action


    
    def _detect_collisions(self, agent_old_positions,new_positions):
        """
        检测碰撞：
            1.顶点碰撞：多个agent 试图占据同一位置
            2.交换碰撞：两个agent 互相交换位置
        
        参数：
            new_positions: list of (x, y), 所有 agent 的新位置
        
        返回：
            collision_flags: list of bool, 每个 agent 是否发生碰撞
        """
        collision_flags = [False] * self.num_agents
        
        # 1.顶点碰撞
        # 检查是否有多个 agent 试图占据同一位置
        position_map = {}   # 这是一个位置到 agent_id 列表的映射
        for i, pos in enumerate(new_positions):
            # 即使 agent 已经 reached，如果它占据的位置有别人想来，也算冲突（已到达的 agent 不会移动，所以它的位置是固定的）
            # 但这里我们只关心“还没到达”的 agent 是否发生了碰撞
            if self.agent_reached[i]:
                continue  # 已到达的 agent 不参与碰撞“动作”，它只是静态障碍物
            
            if pos not in position_map:
                position_map[pos] = []
            position_map[pos].append(i)
        
        # 还要检查有没有撞上“已到达的 agent” (虽然 _is_valid_position 检查过了，但双重保险)
        # 这里其实主要是为了检测多个“未到达的 agent”撞在同一个格子上
        for pos, agent_ids in position_map.items():
            if len(agent_ids) > 1:
                # 多个 agent 试图占据同一位置 -> 发生拥堵
                # 策略：优先级判断，保留距离目标更近（Heuristic > Manhattan）的智能体移动，其他排队（视为碰撞）
                
                # 收集所有竞争者的评分 (heuristic_dist, manhattan_dist, agent_id)
                scores = []
                for agent_id in agent_ids:
                    curr_x, curr_y = agent_old_positions[agent_id]
                    goal_pos = self.agent_goals[agent_id]
                    
                    # 1. 优先比较实际寻路距离 (BFS Heuristic Map)
                    # 注意：map坐标是 [y, x]
                    if config.GUIDANCE_ENABLE and config.GUIDANCE_USE_DISTMAP and self.heuristic_maps and self.heuristic_maps[agent_id] is not None:
                        h_dist = self.heuristic_maps[agent_id][curr_y, curr_x]
                    else:
                        h_dist = self._manhattan_distance((curr_x, curr_y), goal_pos)
                        
                    # 2. 也是比较曼哈顿距离
                    m_dist = self._manhattan_distance((curr_x, curr_y), goal_pos)
                    
                    scores.append((h_dist, m_dist, agent_id))
                
                # 排序：距离越小优先级越高
                scores.sort(key=lambda x: (x[0], x[1]))
                
                # 第一名 (Winner) 此时不标记碰撞，允许移动
                winner_id = scores[0][2]
                
                # 其他所有竞争者标记为碰撞（被迫停在原地）
                for _, _, agent_id in scores:
                    if agent_id != winner_id:
                        collision_flags[agent_id] = True


        # 2.交换碰撞
        # 检查是否有两个 agent 互相交换位置
        for i in range(self.num_agents):
            if self.agent_reached[i]:
                continue  # 已到达的 agent 不参与碰撞“动作”
            
            for j in range(i + 1, self.num_agents):
                if self.agent_reached[j]:
                    continue  # 已到达的 agent 不参与碰撞“动作”
                
                if new_positions[i] == agent_old_positions[j] and new_positions[j] == agent_old_positions[i]:
                    # 交换位置，发生碰撞
                    collision_flags[i] = True
                    collision_flags[j] = True
        
        return collision_flags
    
    
    def _compute_rewards(self, agent_old_positions, actions, collision_flags):
        """
        计算每个 agent 的奖励
        
        参数：
            agent_old_positions: list of (x, y), 移动前的位置
            actions: list of int, 执行的动作
            collision_flags: list of bool, 是否发生碰撞
        
        返回：
            rewards: list of float, 每个 agent 的奖励
        """
        rewards = []
        
        for i in range(self.num_agents):
            reward = 0.0
            
            # 1. 到达目标奖励（只在刚到达的那一步给予）
            if self.agent_reached[i] and agent_old_positions[i] != self.agent_goals[i]:
                reward += config.REWARD_GOAL
                rewards.append(reward)
                continue  # 到达后不再累加其他奖励
            
            # 已经到达的 agent 不再获得任何奖励/惩罚
            if self.agent_reached[i]:
                rewards.append(0.0)
                continue
            
            # 2. 距离改善奖励 (优先使用 BFS 真实路径距离，若关闭则回退到曼哈顿)
            old_x, old_y = agent_old_positions[i]
            x, y = self.agent_positions[i]

            use_bfs = config.GUIDANCE_ENABLE and config.GUIDANCE_USE_DISTMAP and self.heuristic_maps and self.heuristic_maps[i] is not None
            if use_bfs:
                old_real_dist = self.heuristic_maps[i][old_y, old_x]
                if np.isinf(old_real_dist): old_real_dist = 500.0
                new_real_dist = self.heuristic_maps[i][y, x]
                if np.isinf(new_real_dist): new_real_dist = 500.0
            else:
                old_real_dist = self._manhattan_distance((old_x, old_y), self.agent_goals[i])
                new_real_dist = self._manhattan_distance((x, y), self.agent_goals[i])

            dist_delta = old_real_dist - new_real_dist  # 正值表示在真实路径上靠近目标
            reward += config.REWARD_DISTANCE_SCALE * dist_delta
            
            # 3. 碰撞惩罚
            if collision_flags[i]:
                reward += config.REWARD_COLLISION       
            
            # 4. 原地不动惩罚
            if config.RULE_STAGNATION and self.agent_positions[i] == agent_old_positions[i]:
                # 基础惩罚 -0.05
                base_penalty = config.REWARD_STAY  
                
                # 增长系数：每多停一步，额外扣 0.05
                # 第一步扣 -0.05，第二步扣 -0.10，第三步扣 -0.15 ...
                growth_penalty = 2 * self.stagnation_counters[i]
                
                total_stay_penalty = base_penalty - growth_penalty
                
                # 设置下限：防止惩罚无限放大导致梯度爆炸（例如最大不超过碰撞惩罚 -2.0）
                total_stay_penalty = max(total_stay_penalty, -5.0)
                
                reward += total_stay_penalty
            
            if config.RULE_OSCILLATION:
                # === 新增：振荡惩罚 (A->B->A) ===
                # self.agent_positions[i]: 当前新位置 (A) - S(t+1)
                # agent_old_positions[i]: 本次移动前的起步位置 (B) - S(t)
                # self.prev_step_positions[i]: 再上一步的位置 (A) - S(t-1)
                # 只有当确实移动了(防止与原地不动惩罚重复)
                if self.agent_positions[i] != agent_old_positions[i]:
                    if self.prev_step_positions is not None:
                        if self.agent_positions[i] == self.prev_step_positions[i]:
                            reward += config.REWARD_OSCILLATION  # 由配置指定振荡惩罚
                            # 记录振荡禁行：禁止返回上一步 blocked，持续 OSC_BLOCK_STEPS
                            self.osc_blocks[i] = {
                                'blocked': agent_old_positions[i],
                                'remaining': config.OSC_BLOCK_STEPS
                            }


            
            # 5. 时间惩罚（每步都扣）
            reward += config.REWARD_STEP

            # 6. 引导奖励
            if (not self.agent_reached[i]) and config.GUIDANCE_ENABLE and config.GUIDANCE_USE_REWARD:
                best_action = self._get_guidance_action(i, agent_old_positions[i])
                if actions[i] == best_action:
                    reward += config.REWARD_GUIDANCE
            
            rewards.append(reward)

        return rewards
            


    # BFS 预计算距离表
    def _compute_heuristic_maps(self):  # 方法定义，self表示实例本身
        """预计算所有 agent 的全图距离表"""
        self.heuristic_maps = []  #创建一个空列表，稍后存每个agent的距离表
        
        # 遍历每一个 agent，因为大家的终点不同，所以要分别计算
        for i in range(self.num_agents):
            goal_pos = self.agent_goals[i]  # 取出第 i 个人的终点坐标 (x, y)
            
            # 1. 创建空表 (代价矩阵)
            # np.full: 创建一个填满指定数值的数组
            # (size, size): 形状是地图长宽
            # np.inf: 初始值设为“无穷大”，表示还没探索到，或者不可达
            d_map = np.full((self.map_size, self.map_size), np.inf)    
            
            # 2. 初始化队列 (BFS的核心数据结构)
            # deque: 双端队列，性能比 list 好。
            # 里面放的是待探索的格子坐标
            queue = deque([goal_pos])   
            
            # 3. 设置起爆点
            # 把终点那个格子的值设为 0。
            # 注意: numpy 索引通常是 [行, 列]，即 [y, x]，所以这里是 goal_pos[1], goal_pos[0]
            d_map[goal_pos[1], goal_pos[0]] = 0 
            
            # 4. 开始循环扩散 (只要队列不为空就一直做)
            while queue:
                # popleft(): 取出队头元素（就像排队办事，先来的先处理）
                curr_x, curr_y = queue.popleft()
                
                # 获取当前格子的距离值（比如是 0）
                curr_dist = d_map[curr_y, curr_x]
                
                # 5. 遍历上下左右四个邻居
                # for循环一次解包出 dx, dy
                for dx, dy in [(0,1), (0,-1), (1,0), (-1,0)]:
                    prev_x, prev_y = curr_x - dx, curr_y - dy
                    
                    # 检查边界：必须在地图范围内
                    if 0 <= prev_x < self.map_size and 0 <= prev_y < self.map_size:
                        
                        # 检查两个条件：
                        # 1. self.map[...] == 0: 必须是空地，不能穿墙
                        # 2. d_map[...] == np.inf: 必须是“未探索”的。因为 BFS 保证第一次遇到就是最短路，如果已经有值了就不更新。
                        if self.map[prev_y, prev_x] == 0 and d_map[prev_y, prev_x] == np.inf:
                            
                            # 更新邻居距离 = 当前距离 + 1
                            d_map[prev_y, prev_x] = curr_dist + 1
                            
                            # 把这个新发现的邻居加入队列，下一轮用它去感染别人
                            queue.append((prev_x, prev_y))
                            
            # 算完这一张图，存起来
            self.heuristic_maps.append(d_map)       
        
   
    
    
    def _manhattan_distance(self, pos1, pos2):
        """
        计算曼哈顿距离
        
        参数：
            pos1, pos2: (x, y), 两个位置
        
        返回：
            int: 曼哈顿距离
        """
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    
    def _check_done(self):
        """
        判断 episode 是否结束
        
        返回：
            dones: list of bool, 每个 agent 是否结束
        """
        # 全局终止条件
        all_reached = all(self.agent_reached)
        timeout = self.current_step >= self.max_steps
        
        # 如果全局结束，所有 agent 都标记为 done
        if all_reached or timeout:
            return [True] * self.num_agents
        else:
            # 否则，只有到达目标的 agent 标记为 done
            return self.agent_reached.copy()
    
    
    def _get_observations(self):
        """
        获取所有 agent 的观测
        
        返回：
            observations: list of numpy arrays, 每个 agent 的观测 [num_agents, obs_dim]
        """
        observations = []   #所有智能体的观测
        
        for i in range(self.num_agents):
            obs = self._get_single_observation(i)   # 智能体i的观测
            observations.append(obs)
        
        return observations
    
    
    def _get_single_observation(self, agent_id):
        """
        获取单个 agent 的观测
        
        观测组成：
        - 自身信息（4 维）：归一化的 x, y, 到目标的相对 x, 相对 y
        - 局部地图（49 维）：7×7 视野展平
        
        参数：
            agent_id: int, agent 编号
        
        返回：
            obs: numpy array, shape=(obs_dim,)
        """
        x, y = self.agent_positions[agent_id]
        goal_x, goal_y = self.agent_goals[agent_id]
        
        # 1. 自身信息（归一化到 [0, 1] 或 [-1, 1]）
        self_info = np.array([
            x / self.map_size,                    # 归一化 x
            y / self.map_size,                    # 归一化 y
            (goal_x - x) / self.map_size,         # 到目标的相对 x
            (goal_y - y) / self.map_size          # 到目标的相对 y
        ], dtype=np.float32)
        
        # 2. 局部地图（7×7 视野）
        local_map = self._get_local_map(agent_id)
        
        # === 3. 查表获取引导 ===
        if config.GUIDANCE_ENABLE and config.GUIDANCE_USE_OBS:
            guidance_action = self._get_guidance_action(agent_id, (x, y))
        else:
            guidance_action = 0
        
        # 转换成 One-Hot 编码 (例如 action=2 -> [0, 0, 1, 0, 0])
        guidance_vector = np.zeros(config.NUM_ACTIONS, dtype=np.float32)
        if config.GUIDANCE_USE_OBS and config.GUIDANCE_ENABLE:
            guidance_vector[guidance_action] = 1.0
        
        # 拼接观测：把引导向量加到屁股后面
        obs = np.concatenate([self_info, local_map, guidance_vector])
        
        
        return obs
    
    
    def _get_local_map(self, agent_id):
        """
        获取 agent 周围的局部地图
        
        地图编码：
        0 = 空地
        1 = 障碍物
        2 = 其他 agent
        3 = 自己
        4 = 自己的目标
        
        参数：
            agent_id: int, agent 编号
        
        返回：
            local_map: numpy array, shape=(view_size^2,)，展平后的局部地图
        """
        x, y = self.agent_positions[agent_id]
        goal_x, goal_y = self.agent_goals[agent_id]
        
        view_size = 2 * self.view_range + 1  # 7
        local_map = np.zeros((view_size, view_size), dtype=np.float32)
        
        # 遍历局部视野
        for i in range(view_size):
            for j in range(view_size):
                # 计算在全局地图中的坐标
                global_x = x + (i - self.view_range)
                global_y = y + (j - self.view_range)
                
                # 超出边界，视为障碍物
                if global_x < 0 or global_x >= self.map_size or \
                   global_y < 0 or global_y >= self.map_size:
                    local_map[j, i] = 1.0
                    continue
                
                # 检查是否是障碍物
                if self.map[global_y, global_x] == 1:
                    local_map[j, i] = 1.0
                    continue
                
                # 检查是否是自己的目标
                if (global_x, global_y) == (goal_x, goal_y):
                    local_map[j, i] = 4.0
                    continue
                
                # 检查是否是其他 agent
                for other_id in range(self.num_agents):
                    other_x, other_y = self.agent_positions[other_id]
                    if (global_x, global_y) == (other_x, other_y):
                        if other_id == agent_id:
                            local_map[j, i] = 3.0  # 自己
                        else:
                            local_map[j, i] = 2.0  # 其他 agent
                        break
        
        # 展平并归一化到 [0, 1]
        local_map = local_map.flatten() / 4.0  # 除以最大编码值 4
        
        return local_map
    
    
    def get_state_for_render(self):
        """
        获取当前环境状态，供可视化使用
        
        返回：
            state_dict: dict, 包含地图、agent 位置、目标位置等信息
        """
        return {
            'map': self.map.copy(),
            'agent_positions': self.agent_positions.copy(),
            'agent_goals': self.agent_goals.copy(),
            'agent_reached': self.agent_reached.copy(),
            'step': self.current_step
        }