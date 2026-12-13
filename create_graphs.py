import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("graphs", exist_ok=True)

baseline = pd.read_csv("results/baseline_results.csv")
bad = pd.read_csv("results/bad_reward_original_evaluation.csv")
fixed = pd.read_csv("results/fixed_reward_original_evaluation.csv")

# Normalize reward column names
bad = bad.rename(columns={"original_reward": "reward"})
fixed = fixed.rename(columns={"original_reward": "reward"})

names = ["Baseline", "Bad Reward", "Fixed Reward"]

# --------------------------------------------------
# GRAPH 1: Mean Original Reward
# --------------------------------------------------

mean_rewards = [
    baseline["reward"].mean(),
    bad["reward"].mean(),
    fixed["reward"].mean()
]

plt.figure(figsize=(8, 5))
bars = plt.bar(names, mean_rewards)

plt.axhline(0, linewidth=1)
plt.ylabel("Mean Original Gymnasium Reward")
plt.title("Mean Reward Across 100 Evaluation Episodes")

for bar, value in zip(bars, mean_rewards):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        value,
        f"{value:.2f}",
        ha="center",
        va="bottom" if value >= 0 else "top"
    )

plt.tight_layout()
plt.savefig("graphs/mean_reward_comparison.png", dpi=300)
plt.close()


# --------------------------------------------------
# GRAPH 2: Episodes >= 200
# --------------------------------------------------

rates = [
    (baseline["reward"] >= 200).mean() * 100,
    (bad["reward"] >= 200).mean() * 100,
    (fixed["reward"] >= 200).mean() * 100
]

plt.figure(figsize=(8, 5))
bars = plt.bar(names, rates)

plt.ylabel("Episodes Scoring >= 200 (%)")
plt.title("200-Point Benchmark Rate")
plt.ylim(0, 100)

for bar, value in zip(bars, rates):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        value + 2,
        f"{value:.0f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("graphs/benchmark_rate_comparison.png", dpi=300)
plt.close()


# --------------------------------------------------
# GRAPH 3: Average Episode Length
# --------------------------------------------------

average_steps = [
    baseline["steps"].mean(),
    bad["steps"].mean(),
    fixed["steps"].mean()
]

plt.figure(figsize=(8, 5))
bars = plt.bar(names, average_steps)

plt.ylabel("Average Episode Length (Steps)")
plt.title("Episode Length Comparison")

for bar, value in zip(bars, average_steps):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        value + 15,
        f"{value:.0f}",
        ha="center"
    )

plt.tight_layout()
plt.savefig("graphs/episode_length_comparison.png", dpi=300)
plt.close()


# --------------------------------------------------
# GRAPH 4: Reward Distribution
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.hist(
    baseline["reward"],
    bins=20,
    alpha=0.5,
    label="Baseline"
)

plt.hist(
    bad["reward"],
    bins=20,
    alpha=0.5,
    label="Bad Reward"
)

plt.hist(
    fixed["reward"],
    bins=20,
    alpha=0.5,
    label="Fixed Reward"
)

plt.axvline(200, linestyle="--", label="200 benchmark")

plt.xlabel("Original Gymnasium Reward")
plt.ylabel("Number of Episodes")
plt.title("Distribution of Evaluation Rewards")
plt.legend()

plt.tight_layout()
plt.savefig("graphs/reward_distribution.png", dpi=300)
plt.close()


print("=" * 50)
print("GRAPHS CREATED SUCCESSFULLY")
print("=" * 50)

print("graphs/mean_reward_comparison.png")
print("graphs/benchmark_rate_comparison.png")
print("graphs/episode_length_comparison.png")
print("graphs/reward_distribution.png")
