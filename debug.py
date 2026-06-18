import pandas as pd
import numpy as np

gsc      = pd.read_csv("gsc.csv")
pair_db  = pd.read_csv("pair_db.csv")
observed = pd.read_csv("observed_stars.csv")
kv       = np.load("kvector.npz")

m = float(kv["m"])
q = float(kv["q"])
k = kv["k"]
I = kv["I"]
angles_arr = pair_db["angle_deg"].values

def kvector_search(y_obs, tol):
    y_a, y_b = y_obs - tol, y_obs + tol
    j_b = max(0, min(int(np.floor((y_a - q) / m)), len(k) - 1))
    j_t = max(0, min(int(np.ceil ((y_b - q) / m)), len(k) - 1))
    rows = I[k[j_b]:k[j_t]]
    mask = (angles_arr[rows] >= y_a) & (angles_arr[rows] <= y_b)
    return rows[mask]

ra  = np.radians(observed["ra"].values)
dec = np.radians(observed["dec"].values)
obs_vectors = np.column_stack((
    np.cos(dec)*np.cos(ra),
    np.cos(dec)*np.sin(ra),
    np.sin(dec)
))

# Check pair (0,1)
obs_i, obs_j = 0, 1
true_i = int(observed.iloc[obs_i]["star_id"])
true_j = int(observed.iloc[obs_j]["star_id"])

dot       = np.clip(np.dot(obs_vectors[obs_i], obs_vectors[obs_j]), -1, 1)
obs_angle = np.degrees(np.arccos(dot))

print(f"Observed angle (0,1) : {obs_angle:.6f} deg")
print(f"True catalog IDs     : {true_i}, {true_j}")

matched = kvector_search(obs_angle, 0.05)
print(f"K-vector matches     : {len(matched)}")

# Is correct pair in matches?
found = False
for row in matched:
    ci = int(pair_db.iloc[row]["star_id_i"])
    cj = int(pair_db.iloc[row]["star_id_j"])
    if (ci == true_i and cj == true_j) or (ci == true_j and cj == true_i):
        print(f"Correct pair FOUND in candidates at row {row}")
        found = True
        break

if not found:
    print("Correct pair NOT FOUND in candidates")
    true_pair = pair_db[
        ((pair_db["star_id_i"]==true_i) & (pair_db["star_id_j"]==true_j)) |
        ((pair_db["star_id_i"]==true_j) & (pair_db["star_id_j"]==true_i))
    ]
    print(f"True pair entries in pair_db : {len(true_pair)}")
    if len(true_pair) > 0:
        cat_angle = true_pair.iloc[0]["angle_deg"]
        print(f"Catalog angle for true pair  : {cat_angle:.6f} deg")
        print(f"Difference from observed     : {abs(cat_angle - obs_angle):.6f} deg")
    else:
        print("True pair NOT in pair_db at all — angle outside 2-5 deg range!")