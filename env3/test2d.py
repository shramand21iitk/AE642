import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from env2d_fuel import satenv 

# Load trained model
model_path = "PPO_env2d_fuel_2.zip" 
model = PPO.load(model_path)

# Create environment
env = satenv()
obs, info = env.reset()

# Run one full episode
done = False
truncated = False
total_reward = 0
trajectory = {"angle": [], "omega": [], "reward": [], "torque": []}

while not (done or truncated):
    # Model predicts action
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    total_reward += reward
    # Log trajectory
    trajectory["angle"].append(info["angle"])
    trajectory["omega"].append(info["angular_velocity"])
    trajectory["torque"].append(info["torque"])
    trajectory["reward"].append(reward)

print(f"Total reward: {total_reward:.3f}")

# Plot results
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4))
plt.subplot(3, 1, 1)
plt.plot(trajectory["angle"], label="Angle (rad)")
plt.legend()

plt.subplot(3, 1, 2)
plt.plot(trajectory["omega"], label="Angular Velocity (rad/s)")
plt.legend()

plt.subplot(3, 1, 3)
plt.plot(trajectory["torque"], label="Torque (Nm)")
plt.legend()

plt.xlabel("Step")
plt.tight_layout()
plt.show()
