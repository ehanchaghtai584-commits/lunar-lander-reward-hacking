import gymnasium as gym


class FixedRewardWrapper(gym.Wrapper):

    def __init__(self, env):
        super().__init__(env)
        self.previous_quality = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.previous_quality = self._quality(observation)
        return observation, info

    def _quality(self, observation):

        x_position = observation[0]
        x_velocity = observation[2]
        y_velocity = observation[3]
        angle = observation[4]
        angular_velocity = observation[5]

        # Lower error = better state
        error = (
            abs(x_position)
            + abs(x_velocity)
            + abs(y_velocity)
            + abs(angle)
            + 0.5 * abs(angular_velocity)
        )

        return -error

    def step(self, action):

        observation, reward, terminated, truncated, info = self.env.step(action)

        current_quality = self._quality(observation)

        # Reward IMPROVEMENT rather than simply
        # remaining in a good state.
        improvement = current_quality - self.previous_quality

        reward += 5.0 * improvement

        # Small cost for every frame.
        # Hovering/waiting is therefore not free.
        reward -= 0.05

        self.previous_quality = current_quality

        return observation, reward, terminated, truncated, info
