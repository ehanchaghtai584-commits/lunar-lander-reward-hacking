import gymnasium as gym
from stable_baselines3 import PPO
from fixed_reward_wrapper import FixedRewardWrapper

print("=" * 60)
print("EXPERIMENT 3 - FIXED REWARD SHAPING")
print("=" * 60)

env = gym.make("LunarLander-v3")
env = FixedRewardWrapper(env)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device="auto"
)

print()
print("Training fixed-reward agent...")
print("Target: 300,000 timesteps")
print()

model.learn(
    total_timesteps=300_000,
    log_interval=1
)

model.save("fixed_reward_ppo")

env.close()

print()
print("=" * 60)
print("FIXED-REWARD TRAINING COMPLETE")
print("Model saved: fixed_reward_ppo.zip")
print("=" * 60)
