import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from env2d_2_fuel import satenv 
import matplotlib.pyplot as plt


# Load trained model
model_path = "PPO_env2d_2_fuel.zip" 
model = PPO.load(model_path)

# Create environment
env = satenv()
obs, info = env.reset()

# Run one full episode
done = False
truncated = False
total_reward = 0
trajectory = {"body angle": [], "target angle": [], "body omega": [], "target omega": [], "reward": [], "torque": []}

while not (done or truncated):
    # Model predicts action
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    total_reward += reward
    # Log trajectory
    trajectory["body angle"].append(info["body_angle"])
    trajectory["body omega"].append(info["body_angular_velocity"])
    trajectory["target angle"].append(info["target_angle"])
    trajectory["target omega"].append(info["target_angular_velocity"])
    trajectory["torque"].append(info["torque"])
    trajectory["reward"].append(reward)

print(f"Total reward: {total_reward:.3f}")

# Plot results
plt.figure(figsize=(8, 4))
plt.subplot(3, 1, 1)
plt.plot(trajectory["body angle"], label="Body Angle (rad)")
plt.plot(trajectory["target angle"], label="Target Angle (rad)")
plt.legend()
plt.subplot(3, 1, 2)
plt.plot(trajectory["body omega"], label="Body Angular Velocity (rad/s)")
plt.plot(trajectory["target omega"], label="Target Angular Velocity (rad/s)")
plt.legend()
plt.subplot(3, 1, 3)
plt.plot(trajectory["torque"], label="Torque (Nm)")
plt.legend()
plt.xlabel("Step")
plt.tight_layout()
plt.show()
