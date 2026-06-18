import pandas as pd
import numpy as np

print("Loading GSC...")
gsc = pd.read_csv("gsc.csv")

star_ids = gsc["star_id"].values
ra = np.radians(gsc["ra"].values)
dec = np.radians(gsc["dec"].values)

x = np.cos(dec) * np.cos(ra)
y = np.cos(dec) * np.sin(ra)
z = np.sin(dec)
vectors = np.column_stack((x, y, z))

n = len(vectors)
print(f"Total stars: {n}")
print("Computing star pairs...")

all_i, all_j, all_angles = [], [], []

for i in range(n - 1):
    dots = np.clip(vectors[i + 1:] @ vectors[i], -1.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    mask = (ang >= 2.0) & (ang <= 5.0)

    # FIXED: vectorized instead of inner for loop
    valid_idx = np.where(mask)[0]
    all_i.append(np.full(len(valid_idx), star_ids[i]))
    all_j.append(star_ids[i + 1 + valid_idx])
    all_angles.append(ang[valid_idx])

    if i % 1000 == 0:
        print(f"  Processed {i}/{n}")

print("Creating pair database...")
pair_db = pd.DataFrame({
    "star_id_i": np.concatenate(all_i),
    "star_id_j": np.concatenate(all_j),
    "angle_deg": np.concatenate(all_angles)
})

pair_db.to_csv("pair_db.csv", index=False)
print("\nPair database created successfully!")
print("Number of valid pairs:", len(pair_db))
print("Minimum angle:", pair_db["angle_deg"].min())
print("Maximum angle:", pair_db["angle_deg"].max())
print("\nFirst 5 rows:")
print(pair_db.head())