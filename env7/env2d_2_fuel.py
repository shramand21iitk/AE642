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
        self.body_angle = None
        self.body_w = None
        self.target_angle = None
        self.target_w = None
        # Step count
        self.current_step = 0
        # Observation: [angle, angular_velocity]
        self.observation_space = spaces.Box(low=-10, high=10, shape=(4,), dtype=np.float32)
        # Action: control torque
        self.action_space = spaces.Box(low=-0.02, high=0.02, shape=(1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.body_angle = 1.57 * np.random.rand()
        self.body_w = 0.3 * np.random.randn()
        self.target_angle = 1.57 * np.random.rand()
        self.target_w = 0.3 * np.random.randn()
        self.current_step = 0
        obs = np.array([self.body_angle, self.target_angle, self.body_w, self.target_w], dtype=np.float32)
        info = {"body_angle": self.body_angle, "target_angle": self.target_angle, "body_angular_velocity": self.body_w, "target_angular_velocity": self.target_w, "step": self.current_step, "torque": 0}
        return obs, info

    def step(self, action):
        # Clip and unpack action
        T = np.clip(action[0], -0.02, 0.02)
        # Dynamics update (Euler integration)
        w_dot = T / self.Ix
        self.body_w += w_dot * self.dt
        self.body_angle += self.body_w * self.dt
        self.target_angle += self.target_w * self.dt
        # Observation
        obs = np.array([self.body_angle, self.target_angle, self.body_w, self.target_w], dtype=np.float32)
        # Reward: penalize deviation from zero angle and angular velocity
        reward = -math.sqrt((self.body_angle-self.target_angle)**2 + (self.body_w-self.target_w)**2 + 50*T**2)
        # Termination
        terminated = np.abs(self.body_angle-self.target_angle) < 0.01 and np.abs(self.body_w-self.target_w) < 0.01
        truncated = self.current_step >= 1000
        self.current_step += 1
        info = {"body_angle": self.body_angle, "target_angle": self.target_angle, "body_angular_velocity": self.body_w, "target_angular_velocity": self.target_w, "step": self.current_step, "torque": T}
        return obs, reward, terminated, truncated, info