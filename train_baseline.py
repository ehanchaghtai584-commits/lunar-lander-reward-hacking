import gymnasium as gym
from stable_baselines3 import PPO

print("=" * 50)
print("LUNAR LANDER - BASELINE PPO TRAINING")
print("=" * 50)

env = gym.make("LunarLander-v3")

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device="auto"
)

print("\nTraining started...")
print("Target: 300,000 timesteps")
print("Crashes during training are normal.\n")

model.learn(
    total_timesteps=300_000,
    log_interval=1
)

model.save("baseline_ppo")

env.close()

print("\n" + "=" * 50)
print("TRAINING COMPLETE")
print("Model saved: baseline_ppo.zip")
print("=" * 50)
