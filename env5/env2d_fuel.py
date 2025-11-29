import numpy as np
import gymnasium as gym
from gymnasium import spaces
import math

class satenv(gym.Env):
    """Simple satellite attitude dynamics environment (1-axis rotation)."""
    def __init__(self):
        super().__init__()
        # Physical constants
        self.Ix = 0.0417 
        # time step
        self.dt = 0.01
        # State variables
        self.angle = None
        self.w = None
        # Step count
        self.current_step = 0
        # Observation: [angle, angular_velocity]
        self.observation_space = spaces.Box(low=-10, high=10, shape=(3,), dtype=np.float32)
        # Action: control torque
        self.action_space = spaces.Box(low=-0.02, high=0.02, shape=(1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.angle = 1.57 * np.random.rand()
        self.w = 0.1 * np.random.randn()
        self.current_step = 0
        obs = np.array([self.angle, self.w, 0], dtype=np.float32)
        info = {"angle": self.angle, "angular_velocity": self.w, "step": self.current_step}
        return obs, info

    def step(self, action):
        # Clip and unpack action
        T = np.clip(action[0], -0.02, 0.02)
        # Dynamics update (Euler integration)
        w_dot = T / self.Ix
        self.w += w_dot * self.dt
        self.angle += self.w * self.dt
        # Observation
        obs = np.array([self.angle, self.w, T], dtype=np.float32)
        # Reward: penalize deviation from zero angle and angular velocity
        reward = -(self.angle**2 + self.w**2 + 50*(T**2))
        # Termination
        terminated = np.abs(self.angle) < 0.01 and np.abs(self.w) < 0.01
        truncated = self.current_step >= 1000
        self.current_step += 1
        info = {"angle": self.angle, "angular_velocity": self.w, "step": self.current_step, "torque": T}
        return obs, reward, terminated, truncated, info