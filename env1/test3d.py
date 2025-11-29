import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from env1 import satenv 
import matplotlib.pyplot as plt

# Load trained model
model_path = "PPO_env1.zip" 
model = PPO.load(model_path)

# Create environment
env = satenv()
obs, info = env.reset()

# Run one full episode
done = False
truncated = False
total_reward = 0
trajectory = {"C11_b": [], "C12_b": [], "C13_b": [],
            "C21_b": [], "C22_b": [], "C23_b": [],
            "C31_b": [], "C32_b": [], "C33_b": [],
            "C11_t": [], "C12_t": [], "C13_t": [],
            "C21_t": [], "C22_t": [], "C23_t": [],
            "C31_t": [], "C32_t": [], "C33_t": [],
            "omega_x_b": [], "omega_y_b": [], "omega_z_b": [],
            "omega_x_t": [], "omega_y_t": [], "omega_z_t": [],
            "torque_x": [], "torque_y": [], "torque_z": []}

while not (done or truncated):
    # Model predicts action
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    # Log trajectory
    trajectory["C11_b"].append(info["C11_b"])
    trajectory["C12_b"].append(info["C12_b"])
    trajectory["C13_b"].append(info["C13_b"])
    trajectory["C21_b"].append(info["C21_b"])
    trajectory["C22_b"].append(info["C22_b"])
    trajectory["C23_b"].append(info["C23_b"])
    trajectory["C31_b"].append(info["C31_b"])
    trajectory["C32_b"].append(info["C32_b"])
    trajectory["C33_b"].append(info["C33_b"])
    trajectory["C11_t"].append(info["C11_t"])
    trajectory["C12_t"].append(info["C12_t"])
    trajectory["C13_t"].append(info["C13_t"])
    trajectory["C21_t"].append(info["C21_t"])
    trajectory["C22_t"].append(info["C22_t"])
    trajectory["C23_t"].append(info["C23_t"])
    trajectory["C31_t"].append(info["C31_t"])
    trajectory["C32_t"].append(info["C32_t"])
    trajectory["C33_t"].append(info["C33_t"])
    trajectory["omega_x_b"].append(info["omega_x_b"])
    trajectory["omega_y_b"].append(info["omega_y_b"])
    trajectory["omega_y_b"].append(info["omega_y_b"])
    trajectory["omega_x_t"].append(info["omega_x_t"])
    trajectory["omega_y_t"].append(info["omega_y_t"])
    trajectory["omega_y_t"].append(info["omega_y_t"])
    trajectory["torque_x"].append(info["torque_x"])
    trajectory["torque_y"].append(info["torque_y"])
    trajectory["torque_z"].append(info["torque_z"])

print(f"Total reward: {total_reward:.3f}")

# Plot results

plt.figure(figsize=(8, 4))
plt.subplot(3, 1, 1)
plt.plot(trajectory["C11_b"], label="C11_b")
plt.plot(trajectory["C11_t"], label="C11_t")
plt.legend()
plt.subplot(3, 1, 2)
plt.plot(trajectory["C12_b"], label="C12_b")
plt.plot(trajectory["C12_t"], label="C12_t")
plt.legend()
plt.subplot(3, 1, 3)
plt.plot(trajectory["C13_b"], label="C13_b")
plt.plot(trajectory["C13_t"], label="C13_t")
plt.legend()
plt.xlabel("Step")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.subplot(3, 1, 1)
plt.plot(trajectory["C21_b"], label="C21_b")
plt.plot(trajectory["C21_t"], label="C21_t")
plt.legend()
plt.subplot(3, 1, 2)
plt.plot(trajectory["C22_b"], label="C22_b")
plt.plot(trajectory["C22_t"], label="C22_t")
plt.legend()
plt.subplot(3, 1, 3)
plt.plot(trajectory["C23_b"], label="C23_b")
plt.plot(trajectory["C23_t"], label="C23_t")
plt.legend()
plt.xlabel("Step")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.subplot(3, 1, 1)
plt.plot(trajectory["C31_b"], label="C31_b")
plt.plot(trajectory["C31_t"], label="C31_t")
plt.legend()
plt.subplot(3, 1, 2)
plt.plot(trajectory["C32_b"], label="C32_b")
plt.plot(trajectory["C32_t"], label="C32_t")
plt.legend()
plt.subplot(3, 1, 3)
plt.plot(trajectory["C33_b"], label="C33_b")
plt.plot(trajectory["C33_t"], label="C33_t")
plt.legend()
plt.xlabel("Step")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.subplot(3, 1, 1)
plt.plot(trajectory["omega_x_b"], label="omega_x_b")
plt.plot(trajectory["omega_x_t"], label="omega_x_t")
plt.legend()
plt.subplot(3, 1, 2)
plt.plot(trajectory["omega_y_b"], label="omega_y_b")
plt.plot(trajectory["omega_y_t"], label="omega_y_t")
plt.legend()
plt.subplot(3, 1, 3)
plt.plot(trajectory["omega_z_b"], label="omega_z_b")
plt.plot(trajectory["omega_z_t"], label="omega_z_t")
plt.legend()
plt.xlabel("Step")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.subplot(3, 1, 1)
plt.plot(trajectory["torque_x"], label="torque_x")
plt.legend()
plt.subplot(3, 1, 2)
plt.plot(trajectory["torque_y"], label="torque_y")
plt.legend()
plt.subplot(3, 1, 3)
plt.plot(trajectory["torque_z"], label="torque_z")
plt.legend()
plt.xlabel("Step")
plt.tight_layout()
plt.show()