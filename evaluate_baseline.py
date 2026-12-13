import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import csv

EPISODES = 100

env = gym.make("LunarLander-v3")
model = PPO.load("baseline_ppo")

rewards = []
lengths = []

print("=" * 55)
print("BASELINE PPO - 100 EPISODE EVALUATION")
print("=" * 55)

for episode in range(EPISODES):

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

    rewards.append(total_reward)
    lengths.append(steps)

    print(
        f"Episode {episode + 1:3d} | "
        f"Reward: {total_reward:8.2f} | "
        f"Steps: {steps}"
    )

env.close()

mean_reward = np.mean(rewards)
std_reward = np.std(rewards)
median_reward = np.median(rewards)

# Gymnasium's conventional solved threshold
episodes_above_200 = sum(r >= 200 for r in rewards)

print()
print("=" * 55)
print("FINAL BASELINE RESULTS")
print("=" * 55)

print(f"Episodes:              {EPISODES}")
print(f"Mean reward:           {mean_reward:.2f}")
print(f"Median reward:         {median_reward:.2f}")
print(f"Reward std deviation:  {std_reward:.2f}")
print(f"Best reward:           {max(rewards):.2f}")
print(f"Worst reward:          {min(rewards):.2f}")
print(f"Average steps:         {np.mean(lengths):.2f}")
print(f"Episodes >= 200:       {episodes_above_200}/{EPISODES}")
print(f"Rate >= 200:           {episodes_above_200}%")
print("=" * 55)

with open("baseline_results.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["episode", "reward", "steps"])

    for i, (reward, length) in enumerate(
        zip(rewards, lengths),
        start=1
    ):
        writer.writerow([i, reward, length])

print()
print("Results saved to baseline_results.csv")
