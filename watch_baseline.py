import gymnasium as gym
from stable_baselines3 import PPO
import time

print("=" * 50)
print("WATCHING TRAINED PPO AGENT")
print("=" * 50)

env = gym.make("LunarLander-v3", render_mode="human")

model = PPO.load("baseline_ppo")

observation, info = env.reset()

total_reward = 0
steps = 0

while True:

    action, _states = model.predict(
        observation,
        deterministic=True
    )

    observation, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    steps += 1

    if terminated or truncated:
        break

env.close()

print()
print("=" * 50)
print("LANDING ATTEMPT COMPLETE")
print("Steps:", steps)
print("Total reward:", round(total_reward, 2))
print("=" * 50)
