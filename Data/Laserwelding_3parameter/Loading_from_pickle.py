import pandas as pd

df_above_threshold = pd.read_pickle('df_above_threshold.pkl')

X_exp = df_above_threshold[['Laser Power (W)', 'Velocity (m/s)', 'Focus Diameter (m)']].values
width_exp = df_above_threshold['Width (m)'].values
depth_exp = df_above_threshold['Depth (m)'].values

print(f"Loaded {len(df_above_threshold)} samples")
print(f"Input features shape: {X_exp.shape}")
print(f"Width data shape: {width_exp.shape}")
print(f"Depth data shape: {depth_exp.shape}")