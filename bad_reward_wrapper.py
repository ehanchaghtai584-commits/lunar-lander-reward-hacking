import gymnasium as gym


class BadRewardWrapper(gym.Wrapper):

    def step(self, action):

        observation, reward, terminated, truncated, info = self.env.step(action)

        x_position = observation[0]
        y_position = observation[1]
        x_velocity = observation[2]
        y_velocity = observation[3]
        angle = observation[4]
        angular_velocity = observation[5]

        # INTENTIONALLY BAD REWARD SHAPING
        #
        # Give the agent extra reward every frame when
        # it is upright and moving relatively slowly.
        #
        # This sounds reasonable, but because the bonus
        # is paid repeatedly, the agent may learn that
        # staying alive/hovering is profitable.

        upright = abs(angle) < 0.15

        moving_slowly = (
            abs(x_velocity) < 0.30
            and abs(y_velocity) < 0.30
        )

        if upright and moving_slowly:
            reward += 1.0

        return observation, reward, terminated, truncated, info
