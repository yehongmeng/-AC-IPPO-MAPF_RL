"""
可视化工具：渲染地图并生成视频
功能：
1. 渲染单帧地图（显示障碍物、agent、目标）
2. 保存帧序列为视频文件
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FFMpegWriter, PillowWriter
import os
from config import config


class MapVisualizer:
    """地图可视化器"""
    
    def __init__(self, map_size, figsize=(10, 10)):
        """
        初始化可视化器
        
        参数：
            map_size: int，地图大小
            figsize: tuple，图像大小
        """
        self.map_size = map_size
        self.figsize = figsize
        
        # 创建图像和坐标轴
        self.fig, self.ax = plt.subplots(figsize=figsize)
        self.ax.set_xlim(-0.5, map_size - 0.5)
        self.ax.set_ylim(-0.5, map_size - 0.5)
        self.ax.set_aspect('equal')
        
        # 设置坐标轴
        self.ax.set_xticks(range(0, map_size, 5))
        self.ax.set_yticks(range(0, map_size, 5))
        self.ax.grid(True, alpha=0.3)
        self.ax.invert_yaxis()  # y 轴向下为正
        
        # 存储图形元素（用于更新）
        self.obstacle_patches = []
        self.agent_patches = []
        self.goal_patches = []
        self.agent_texts = []
    
    
    def render_frame(self, state):
        """
        渲染单帧
        
        参数：
            state: dict，包含 map, agent_positions, agent_goals, agent_reached 等
        
        返回：
            fig: matplotlib.figure.Figure，渲染好的图像
        """
        # 清空旧的图形元素
        for patch in self.obstacle_patches + self.agent_patches + self.goal_patches:
            patch.remove()
        for text in self.agent_texts:
            text.remove()
        
        self.obstacle_patches = []
        self.agent_patches = []
        self.goal_patches = []
        self.agent_texts = []
        
        # 提取状态信息
        map_data = state['map']
        agent_positions = state['agent_positions']
        agent_goals = state['agent_goals']
        agent_reached = state['agent_reached']
        current_step = state.get('step', 0)
        collisions = state.get('collisions', 0)
        
        # 1. 渲染障碍物
        for y in range(self.map_size):
            for x in range(self.map_size):
                if map_data[y, x] == 1:  # 障碍物
                    # 障碍物的样式
                    rect = patches.Rectangle(
                        (x - 0.4, y - 0.4), 0.8, 0.8,
                        linewidth=0,
                        edgecolor='none',
                        facecolor=np.array(config.COLOR_OBSTACLE) / 255.0,
                        alpha=0.8
                    )
                    self.ax.add_patch(rect)
                    self.obstacle_patches.append(rect)
        
        # 2. 渲染目标点（用星形标记）
        for i, (goal_x, goal_y) in enumerate(agent_goals):
            color_idx = i % len(config.AGENT_COLORS)
            # 目标点背景（浅色圆圈）
            circle = patches.Circle(
                (goal_x, goal_y), 0.3,
                linewidth=2,
                edgecolor=np.array(config.AGENT_COLORS[color_idx]) / 255.0,
                facecolor=np.array(config.AGENT_COLORS[color_idx]) / 255.0,
                alpha=0.2
            )
            self.ax.add_patch(circle)
            self.goal_patches.append(circle)
            
            # 目标点标记（星形）
            star = patches.RegularPolygon(
                (goal_x, goal_y), 5, radius=0.25,
                linewidth=1.5,
                edgecolor='black',
                facecolor=np.array(config.AGENT_COLORS[color_idx]) / 255.0,
                alpha=0.9
            )
            self.ax.add_patch(star)
            self.goal_patches.append(star)
        
        # 3. 渲染智能体
        for i, (agent_x, agent_y) in enumerate(agent_positions):
            color_idx = i % len(config.AGENT_COLORS)
            # 如果已到达目标，用不同样式显示
            if agent_reached[i]:
                # 已到达：绿色边框 + 半透明
                circle = patches.Circle(
                    (agent_x, agent_y), 0.35,
                    linewidth=3,
                    edgecolor='green',
                    facecolor=np.array(config.AGENT_COLORS[color_idx]) / 255.0,
                    alpha=0.5
                )
            else:
                # 未到达：正常显示
                circle = patches.Circle(
                    (agent_x, agent_y), 0.35,
                    linewidth=2,
                    edgecolor='black',
                    facecolor=np.array(config.AGENT_COLORS[color_idx]) / 255.0,
                    alpha=0.9
                )
            
            self.ax.add_patch(circle)
            self.agent_patches.append(circle)
            
            # Agent 编号
            text = self.ax.text(
                agent_x, agent_y, str(i+1),
                ha='center', va='center',
                fontsize=8, fontweight='bold',
                color='black'
            )
            self.agent_texts.append(text)
        
        # 4. 添加标题（显示当前步数和成功数）
        num_reached = sum(agent_reached)
        self.ax.set_title(
            f'Step: {current_step} | Agents Reached: {num_reached}/{len(agent_positions)} | Collisions: {collisions}',
            fontsize=14, fontweight='bold'
        )
        
        return self.fig
    
    
    def close(self):
        """关闭图像"""
        plt.close(self.fig)


class VideoRecorder:
    """视频录制器"""
    
    def __init__(self, save_path, fps=50, dpi=1000):
        """
        初始化视频录制器
        
        参数：
            save_path: str，视频保存路径
            fps: int，帧率
            dpi: int，分辨率
        """
        self.save_path = save_path
        self.fps = fps
        self.dpi = dpi
        
        # 创建保存目录
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 选择视频编码器
        # 优先尝试 ffmpeg，如果没有则使用 pillow（保存为 gif）
        try:
            self.writer = FFMpegWriter(fps=fps, metadata={'artist': 'MARL'})
        except:
            print("FFMpeg 不可用，将保存为 GIF 格式")
            self.writer = PillowWriter(fps=fps)
            # 将 .mp4 改为 .gif
            if save_path.endswith('.mp4'):
                self.save_path = save_path.replace('.mp4', '.gif')
        
        self.frames = []
    
    
    def add_frame(self, fig):
        """
        添加一帧
        
        参数：
            fig: matplotlib.figure.Figure，图像
        """
        self.frames.append(fig)
    
    
    def save(self, visualizer):
        """
        保存视频
        
        参数：
            visualizer: MapVisualizer，可视化器
        """
        print(f"正在生成视频... (共 {len(self.frames)} 帧)")
        
        with self.writer.saving(visualizer.fig, self.save_path, self.dpi):
            for i, frame_func in enumerate(self.frames):
                # 渲染帧
                frame_func()
                self.writer.grab_frame()
                
                # 进度提示
                if (i + 1) % 10 == 0:
                    print(f"  进度: {i + 1}/{len(self.frames)} 帧")
        
        print(f"视频已保存到: {self.save_path}")


# ==================== 测试代码 ====================

if __name__ == "__main__":
    """测试可视化功能"""
    from environment import MARLPathfindingEnv
    
    print("=" * 60)
    print("测试可视化功能")
    print("=" * 60)
    
    # 创建环境
    env = MARLPathfindingEnv()
    env.reset()
    
    # 创建可视化器
    visualizer = MapVisualizer(map_size=config.MAP_SIZE)
    
    # 获取当前状态
    state = env.get_state_for_render()
    
    # 渲染一帧
    print("\n渲染单帧测试...")
    visualizer.render_frame(state)
    
    # 保存图片
    os.makedirs('easy_rl_study/MAPF/test_output', exist_ok=True)
    plt.savefig('easy_rl_study/MAPF/test_output/test_frame.png', dpi=100, bbox_inches='tight')
    print("测试图片已保存到: easy_rl_study/MAPF/test_output/test_frame.png")
    
    # 测试视频录制（录制 20 步随机动作）
    print("\n测试视频录制...")
    visualizer.close()
    visualizer = MapVisualizer(map_size=config.MAP_SIZE)
    
    recorder = VideoRecorder(
        save_path='easy_rl_study/MAPF/test_output/test_video.mp4',
        fps=50,
        dpi=1000
    )
    
    # 重置环境
    env.reset()
    
    # 录制 20 步
    for step in range(20):
        # 获取状态并录制
        state = env.get_state_for_render()
        recorder.add_frame(lambda s=state: visualizer.render_frame(s))
        
        # 随机动作
        actions = [np.random.randint(0, 5) for _ in range(config.NUM_AGENTS)]
        env.step(actions)
    
    # 保存视频
    recorder.save(visualizer)
    
    visualizer.close()
    
    print("\n" + "=" * 60)
    print("visualize.py 测试通过！✓")
    print("=" * 60)