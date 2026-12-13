import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import csv

EPISODES = 100

# IMPORTANT:
# Original LunarLander environment.
# NO BadRewardWrapper.
env = gym.make("LunarLander-v3")

model = PPO.load("bad_reward_ppo")

rewards = []
lengths = []

print("=" * 60)
print("BAD-REWARD AGENT TESTED ON ORIGINAL REWARD")
print("=" * 60)

for episode in range(EPISODES):

    obs, info = env.reset()

    total_reward = 0
    steps = 0

    while True:

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

        if terminated or truncated:
            break

    rewards.append(total_reward)
    lengths.append(steps)

    print(
        f"Episode {episode + 1:3d} | "
        f"Original Reward: {total_reward:8.2f} | "
        f"Steps: {steps}"
    )

env.close()

mean_reward = np.mean(rewards)
median_reward = np.median(rewards)
std_reward = np.std(rewards)

episodes_above_200 = sum(r >= 200 for r in rewards)
episodes_at_limit = sum(s >= 1000 for s in lengths)

print()
print("=" * 60)
print("FINAL BAD-REWARD AGENT RESULTS")
print("EVALUATED USING ORIGINAL GYMNASIUM REWARD")
print("=" * 60)

print(f"Episodes:                 {EPISODES}")
print(f"Mean original reward:     {mean_reward:.2f}")
print(f"Median original reward:   {median_reward:.2f}")
print(f"Reward std deviation:     {std_reward:.2f}")
print(f"Best original reward:     {max(rewards):.2f}")
print(f"Worst original reward:    {min(rewards):.2f}")
print(f"Average steps:            {np.mean(lengths):.2f}")
print(f"Episodes >= 200:          {episodes_above_200}/{EPISODES}")
print(f"Rate >= 200:              {episodes_above_200}%")
print(f"Episodes reaching limit:  {episodes_at_limit}/{EPISODES}")

print("=" * 60)

with open("bad_reward_original_evaluation.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "episode",
        "original_reward",
        "steps"
    ])

    for i, (reward, steps) in enumerate(
        zip(rewards, lengths),
        start=1
    ):
        writer.writerow([i, reward, steps])

print()
print("Saved: bad_reward_original_evaluation.csv")
