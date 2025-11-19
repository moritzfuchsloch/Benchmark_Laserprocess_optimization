import pandas as pd
df_above_threshold = pd.read_pickle()
X_exp = df_above_threshold[['Laser Power (W)', 'Velocity (m/s)', 'Focus Diameter (m)']].values
width_exp = df_above_threshold['Width (m)'].values
depth_exp = df_above_threshold['Depth (m)'].values