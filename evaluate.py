"""
推理脚本：加载训练好的模型并生成视频
功能：
1. 加载训练好的模型
2. 运行完整的 episode（无探索）
3. 渲染每一步并生成视频
"""

import os
import numpy as np
import torch
from environment import MARLPathfindingEnv
from agent import IPPOAgent
from visualize import MapVisualizer, VideoRecorder
from config import config
import plot_curve


def evaluate_and_render(
    model_path,
    num_episodes=1,
    video_name=None,
    device='cuda'
):
    """
    评估模型并生成视频
    
    参数：
        model_path: str，模型文件路径
        num_episodes: int，运行的 episode 数量
        video_name: str，视频文件名（默认使用 config 中的设置）
        device: str，设备
    
    返回：
        stats: dict，评估统计信息
    """
    # 设置视频名称
    if video_name is None:
        video_name = config.VIDEO_NAME
    
    video_path = os.path.join(config.VIDEO_SAVE_PATH, video_name)
    
    # 1. 加载模型
    print("=" * 80)
    print("加载训练好的模型...")
    print("=" * 80)
    
    agent = IPPOAgent(
        obs_dim=config.OBS_DIM,
        action_dim=config.NUM_ACTIONS,
        device=device
    )
    agent.load(model_path)
    
    # 2. 创建环境
    env = MARLPathfindingEnv()
    
    # 3. 创建可视化器和视频录制器
    visualizer = MapVisualizer(map_size=config.MAP_SIZE, figsize=(12, 12))
    recorder = VideoRecorder(
        save_path=video_path,
        fps=config.RENDER_FPS,
        dpi=120
    )
    
    # 4. 运行 episode 并录制
    total_reward = 0.0
    total_steps = 0
    total_success = 0
    total_collisions = 0
    
    for episode_idx in range(num_episodes):
        print(f"\n运行 Episode {episode_idx + 1}/{num_episodes}...")
        
        # 重置环境
        obs = env.reset()
        episode_reward = 0.0
        episode_steps = 0
        episode_collisions = 0
        done = False
        hidden = np.zeros((config.NUM_AGENTS, config.HIDDEN_DIM), dtype=np.float32) if config.USE_GRU else None
        
        # 录制初始帧
        state = env.get_state_for_render()
        state['collisions'] = episode_collisions
        recorder.add_frame(lambda s=state: visualizer.render_frame(s))
        
        # 运行 episode
        while not done:
            # 选择动作（确定性策略，无探索）
            actions, _, _, next_hidden, _ = agent.select_action(obs, hidden, deterministic=True)
            
            # 执行动作
            obs, rewards, dones, info = env.step(actions)

            if config.USE_GRU and next_hidden is not None:
                for idx, done_flag in enumerate(dones):
                    if done_flag:
                        next_hidden[idx] = 0.0
            hidden = next_hidden if next_hidden is not None else hidden
            
            # 录制当前帧
            # 统计
            episode_reward += np.mean(rewards)
            episode_steps += 1
            episode_collisions += info['collision_count']

            # 录制当前帧
            state = env.get_state_for_render()
            state['collisions'] = episode_collisions
            recorder.add_frame(lambda s=state: visualizer.render_frame(s))
            
            # 检查是否结束
            done = all(dones)
            
            if episode_steps >= config.MAX_EPISODE_STEPS:
                break
            
            # 打印进度
            if episode_steps % 20 == 0:
                print(f"  Step {episode_steps}: {info['agents_reached']}/{config.NUM_AGENTS} agents reached")
        
        # Episode 结束统计
        success_rate = info['agents_reached'] / config.NUM_AGENTS
        
        print(f"\nEpisode {episode_idx + 1} 完成:")
        print(f"  步数: {episode_steps}")
        print(f"  成功率: {success_rate:.2f} ({info['agents_reached']}/{config.NUM_AGENTS})")
        print(f"  平均奖励: {episode_reward:.2f}")
        print(f"  碰撞次数: {episode_collisions}")
        
        # 累计统计
        total_reward += episode_reward
        total_steps += episode_steps
        total_success += info['agents_reached']
        total_collisions += episode_collisions
    
    # 5. 保存视频
    print("\n" + "=" * 80)
    print("生成视频...")
    print("=" * 80)
    recorder.save(visualizer)
    
    # 6. 清理
    visualizer.close()
    
    # 7. 返回统计信息
    stats = {
        'avg_reward': total_reward / num_episodes,
        'avg_steps': total_steps / num_episodes,
        'success_rate': total_success / (num_episodes * config.NUM_AGENTS),
        'avg_collisions': total_collisions / num_episodes
    }
    
    print("\n" + "=" * 80)
    print("评估完成！")
    print("=" * 80)
    print(f"地图大小: {config.MAP_SIZE}x{config.MAP_SIZE}")
    print(f"智能体数量: {config.NUM_AGENTS}")
    print(f"障碍物数量: {config.NUM_OBSTACLES}       障碍物密度: {config.NUM_OBSTACLES / (config.MAP_SIZE**2):.2%}")
    print(f"平均奖励: {stats['avg_reward']:.2f}")
    print(f"平均步数: {stats['avg_steps']:.1f}")
    print(f"成功率: {stats['success_rate']:.2%}")
    print(f"平均碰撞: {stats['avg_collisions']:.1f}")
    print(f"\n视频已保存到: {video_path}")
    print("=" * 80)
    
    return stats


def evaluate_multiple_models(device='cuda'):
    """
    评估多个模型（如果有多个检查点）
    
    参数：
        device: str，设备
    """
    models_dir = config.MODEL_SAVE_PATH
    
    # 查找所有模型文件
    model_files = []
    if os.path.exists(models_dir):
        for file in os.listdir(models_dir):
            if file.endswith('.pth'):
                model_files.append(file)
    
    if not model_files:
        print(f"错误: 在 {models_dir} 中没有找到任何模型文件")
        return
    
    print(f"找到 {len(model_files)} 个模型文件:")
    for i, file in enumerate(model_files):
        print(f"  {i + 1}. {file}")
    
    print("\n请选择要评估的模型:")
    print("  0. 评估所有模型")
    print("  1-N. 评估单个模型")
    
    choice = input("请输入选择: ").strip()
    
    if choice == '0':
        # 评估所有模型
        for model_file in model_files:
            model_path = os.path.join(models_dir, model_file)
            video_name = f"video_{model_file.replace('.pth', '.mp4')}"
            
            print(f"\n{'=' * 80}")
            print(f"评估模型: {model_file}")
            print(f"{'=' * 80}")
            
            evaluate_and_render(
                model_path=model_path,
                num_episodes=1,
                video_name=video_name,
                device=device
            )
    else:
        # 评估单个模型
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(model_files):
                model_file = model_files[idx]
                model_path = os.path.join(models_dir, model_file)
                
                evaluate_and_render(
                    model_path=model_path,
                    num_episodes=1,
                    device=device
                )
            else:
                print("无效的选择")
        except ValueError:
            print("无效的输入")



# ==================== 主函数 ====================

def main():
    """主函数"""
    
    # 检查设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}\n")
    
    # 检查是否有最佳模型
    best_model_path = os.path.join(config.MODEL_SAVE_PATH, 'best_model.pth')
    
    if os.path.exists(best_model_path):
        print("找到最佳模型，开始评估...")
        evaluate_and_render(
            model_path=best_model_path,
            num_episodes=1,
            device=device
        )
    else:
        print("未找到 best_model.pth，尝试查找其他模型...")
        evaluate_multiple_models(device=device)


if __name__ == "__main__":
    main()