import os, pandas as pd, matplotlib.pyplot as plt

log_root = r'logs2d_2_fuel'
monitor_files = []
for root, _, files in os.walk(log_root):
    for f in files:
        if f.endswith('monitor.csv'):
            monitor_files.append(os.path.join(root, f))

if not monitor_files:
    raise FileNotFoundError("No monitor.csv file found under logs1/")

df = pd.read_csv(monitor_files[0], skiprows=1)
df['cumulative_timesteps'] = df['l'].cumsum()

plt.figure(figsize=(8,5))
plt.plot(df['cumulative_timesteps'], df['r'])
plt.xlabel('Timesteps')
plt.ylabel('Episode Reward')
plt.title('Reward vs Timesteps')
plt.grid(True)
plt.show()