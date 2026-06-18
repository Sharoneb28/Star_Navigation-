import pandas as pd
import numpy as np

# Load data
pair_db = pd.read_csv("pair_db.csv")
kv = np.load("kvector.npz")
s = kv["s"]
I = kv["I"]
k = kv["k"]
m = float(kv["m"])
q = float(kv["q"])
angles = pair_db["angle_deg"].values  # load once as numpy array

# K-vector search function
def kvector_search(y_obs, tol):
    y_a = y_obs - tol
    y_b = y_obs + tol

    j_b = int(np.floor((y_a - q) / m))
    j_t = int(np.ceil ((y_b - q) / m))

    j_b = max(0, min(j_b, len(k) - 1))
    j_t = max(0, min(j_t, len(k) - 1))

    k_start = k[j_b]
    k_end   = k[j_t]

    candidate_rows = I[k_start:k_end]

    # Vectorized boundary trimming (no Python loop)
    candidate_angles = angles[candidate_rows]
    valid_mask = (candidate_angles >= y_a) & (candidate_angles <= y_b)
    return candidate_rows[valid_mask]

# Test query
y_obs = 3.5
tol   = 0.05
matches = kvector_search(y_obs, tol)

# Brute force verification
y_a = y_obs - tol
y_b = y_obs + tol
brute = pair_db[(pair_db["angle_deg"] >= y_a) & (pair_db["angle_deg"] <= y_b)]

print(f"Query: {y_obs} ± {tol} deg")
print(f"K-vector matches  : {len(matches)}")
print(f"Brute force matches: {len(brute)}")
print(f"Match: {len(matches) == len(brute)}")

print("\nFirst 10 matching pairs:")
for row in matches[:10]:
    pair = pair_db.iloc[row]
    print(f"  Star {int(pair['star_id_i']):5d} <-> Star {int(pair['star_id_j']):5d}  Angle = {pair['angle_deg']:.6f} deg")