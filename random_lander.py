import gymnasium as gym

# Create Lunar Lander with a visible window
env = gym.make("LunarLander-v3", render_mode="human")

observation, info = env.reset()

print("Starting Lunar Lander!")
print("Initial observation:")
print(observation)

episode_reward = 0
step_number = 0

while True:
    # Randomly choose one of the 4 actions
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    episode_reward += reward
    step_number += 1

    print(f"Step {step_number}")
    print("Observation:", observation)
    print("Action:", action)
    print("Reward:", reward)
    print()

    if terminated or truncated:
        break

env.close()

print("-----------------------------")
print("LANDING ATTEMPT FINISHED")
print("Total steps:", step_number)
print("Total reward:", episode_reward)
print("-----------------------------")
