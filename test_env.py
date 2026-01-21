"""测试环境是否正常工作"""
import numpy as np
from environment import MARLPathfindingEnv

# 创建环境
env = MARLPathfindingEnv()

# 重置环境
obs = env.reset()
print(f"观测维度: {obs[0].shape}")  # 应该是 (53,)
print(f"Agent 数量: {len(obs)}")    # 应该是 10

# 随机执行 10 步
for step in range(10):
    # 随机动作
    actions = [np.random.randint(0, 5) for _ in range(env.num_agents)]
    
    # 执行
    obs, rewards, dones, info = env.step(actions)
    
    print(f"\nStep {step + 1}:")
    print(f"  奖励: {[f'{r:.2f}' for r in rewards]}")
    print(f"  碰撞数: {info['collision_count']}")
    print(f"  到达数: {info['agents_reached']}")
    
    if all(dones):
        print("All agents done!")
        break

print("\n环境测试通过！")