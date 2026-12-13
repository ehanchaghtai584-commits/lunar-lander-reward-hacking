import gymnasium as gym
from stable_baselines3 import PPO
from fixed_reward_wrapper import FixedRewardWrapper

print("=" * 55)
print("WATCHING FIXED-REWARD PPO AGENT")
print("=" * 55)

env = gym.make("LunarLander-v3", render_mode="human")
env = FixedRewardWrapper(env)

model = PPO.load("fixed_reward_ppo")

obs, info = env.reset()

total_reward = 0
steps = 0

while True:

    action, _ = model.predict(obs, deterministic=True)

    obs, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    steps += 1

    if terminated or truncated:
        break

env.close()

print()
print("=" * 55)
print("FIXED-REWARD ATTEMPT COMPLETE")
print("Steps:", steps)
print("SHAPED reward:", round(total_reward, 2))
print("=" * 55)
