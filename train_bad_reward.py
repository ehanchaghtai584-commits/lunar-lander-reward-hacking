import gymnasium as gym
from stable_baselines3 import PPO
from bad_reward_wrapper import BadRewardWrapper

print("=" * 55)
print("EXPERIMENT 2 - INTENTIONALLY BAD REWARD")
print("=" * 55)

env = gym.make("LunarLander-v3")
env = BadRewardWrapper(env)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device="auto"
)

print()
print("Training bad-reward agent...")
print("Target: 300,000 timesteps")
print()

model.learn(
    total_timesteps=300_000,
    log_interval=1
)

model.save("bad_reward_ppo")

env.close()

print()
print("=" * 55)
print("BAD-REWARD TRAINING COMPLETE")
print("Model saved: bad_reward_ppo.zip")
print("=" * 55)
