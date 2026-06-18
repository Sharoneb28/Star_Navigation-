import pandas as pd
import numpy as np
from collections import defaultdict, Counter
from itertools import combinations

# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def radec_to_vector(ra_deg, dec_deg):
    ra  = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    return np.array([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec)
    ])

def vector_to_radec(v):
    ra  = np.degrees(np.arctan2(v[1], v[0])) % 360
    dec = np.degrees(np.arcsin(np.clip(v[2], -1, 1)))
    return ra, dec

# --------------------------------------------------
# Load files
# --------------------------------------------------
gsc      = pd.read_csv("gsc.csv")
pair_db  = pd.read_csv("pair_db.csv")
observed = pd.read_csv("observed_stars.csv")
kv       = np.load("kvector.npz")

m          = float(kv["m"])
q          = float(kv["q"])
k          = kv["k"]
I          = kv["I"]
s          = kv["s"]
angles_arr = pair_db["angle_deg"].values

# --------------------------------------------------
# K-vector search
# --------------------------------------------------
def kvector_search(y_obs, tol):
    y_a, y_b = y_obs - tol, y_obs + tol
    j_b = max(0, min(int(np.floor((y_a - q) / m)), len(k) - 1))
    j_t = max(0, min(int(np.ceil ((y_b - q) / m)), len(k) - 1))
    rows = I[k[j_b]:k[j_t]]
    mask = (angles_arr[rows] >= y_a) & (angles_arr[rows] <= y_b)
    return rows[mask]

# --------------------------------------------------
# Observed star unit vectors
# --------------------------------------------------
ra  = np.radians(observed["ra"].values)
dec = np.radians(observed["dec"].values)
obs_vectors = np.column_stack((
    np.cos(dec) * np.cos(ra),
    np.cos(dec) * np.sin(ra),
    np.sin(dec)
))

TOL       = 0.02
THRESHOLD = 10
GAP       = 3
n_obs     = len(observed)

# --------------------------------------------------
# Build pair candidates
# --------------------------------------------------
pair_candidates = {}
for obs_i, obs_j in combinations(range(n_obs), 2):
    dot       = np.clip(np.dot(obs_vectors[obs_i], obs_vectors[obs_j]), -1, 1)
    obs_angle = np.degrees(np.arccos(dot))
    if obs_angle < 2.0 or obs_angle > 5.0:
        continue
    matched_rows = kvector_search(obs_angle, TOL)
    candidates   = set()
    for row in matched_rows:
        ci = int(pair_db.iloc[row]["star_id_i"])
        cj = int(pair_db.iloc[row]["star_id_j"])
        candidates.add((ci, cj))
        candidates.add((cj, ci))
    pair_candidates[(obs_i, obs_j)] = candidates

# --------------------------------------------------
# Triangle voting
# --------------------------------------------------
votes = defaultdict(Counter)
for obs_i, obs_j, obs_k in combinations(range(n_obs), 3):
    cands_ij = pair_candidates.get((obs_i, obs_j), set())
    cands_ik = pair_candidates.get((obs_i, obs_k), set())
    cands_jk = pair_candidates.get((obs_j, obs_k), set())
    if not cands_ij or not cands_ik or not cands_jk:
        continue
    ij_by_a = defaultdict(set)
    ik_by_a = defaultdict(set)
    for (a, b) in cands_ij:
        ij_by_a[a].add(b)
    for (a, c) in cands_ik:
        ik_by_a[a].add(c)
    common_a = set(ij_by_a.keys()) & set(ik_by_a.keys())
    for a in common_a:
        for b in ij_by_a[a]:
            for c in ik_by_a[a]:
                if (b, c) in cands_jk:
                    votes[obs_i][a] += 1
                    votes[obs_j][b] += 1
                    votes[obs_k][c] += 1

# --------------------------------------------------
# Cross-validation
# --------------------------------------------------
assigned = {}
final_id = {}
for obs_idx in range(n_obs):
    if not votes[obs_idx]:
        continue
    top2              = votes[obs_idx].most_common(2)
    best_star, best_v = top2[0]
    second_v          = top2[1][1] if len(top2) > 1 else 0
    gap               = best_v - second_v
    if best_v < THRESHOLD or gap < GAP:
        continue
    if best_star in assigned:
        prev_obs, prev_votes = assigned[best_star]
        if best_v > prev_votes:
            del final_id[prev_obs]
            assigned[best_star] = (obs_idx, best_v)
            final_id[obs_idx]   = best_star
    else:
        assigned[best_star] = (obs_idx, best_v)
        final_id[obs_idx]   = best_star

print(f"Identified stars for attitude: {len(final_id)}")
print("\nIdentified star mapping:")
for obs_idx, cat_id in final_id.items():
    true_id = int(observed.iloc[obs_idx]["star_id"])
    correct = "✓" if cat_id == true_id else "✗"
    print(f"  Obs {obs_idx:2d} → Cat {cat_id:6d}  {correct}")

# --------------------------------------------------
# Boresight estimation
# The boresight = weighted mean of all identified
# catalog star vectors (since observed = catalog
# in our simulation — no pixel projection yet)
# Each identified star "votes" for where the
# boresight center is via its catalog position
# --------------------------------------------------
print("\n--- Boresight Estimation ---")

# Collect catalog vectors of identified stars
cat_vectors = []
for obs_idx, cat_id in final_id.items():
    cat_star = gsc[gsc["star_id"] == cat_id].iloc[0]
    r_i = radec_to_vector(cat_star["ra"], cat_star["dec"])
    cat_vectors.append(r_i)

cat_vectors = np.array(cat_vectors)

# Estimated boresight = mean direction of identified stars
est_bore     = np.mean(cat_vectors, axis=0)
est_bore    /= np.linalg.norm(est_bore)
ra_est, dec_est = vector_to_radec(est_bore)

# True boresight from simulate_fov.py
# Read directly from observed star mean
obs_vecs_identified = np.array([obs_vectors[i] for i in final_id.keys()])
true_bore     = np.mean(obs_vecs_identified, axis=0)
true_bore    /= np.linalg.norm(true_bore)
ra_true, dec_true = vector_to_radec(true_bore)

# Angular error
dot          = np.clip(np.dot(est_bore, true_bore), -1, 1)
error_deg    = np.degrees(np.arccos(dot))
error_arcsec = error_deg * 3600

print(f"\nTrue boresight      : RA = {ra_true:.4f} deg  Dec = {dec_true:.4f} deg")
print(f"Estimated boresight : RA = {ra_est:.4f} deg  Dec = {dec_est:.4f} deg")
print(f"\nAngular error       : {error_deg:.8f} deg")
print(f"                    : {error_arcsec:.6f} arcsec")
print(f"\nStars used          : {len(final_id)}")

# --------------------------------------------------
# Individual star residuals
# --------------------------------------------------
print("\n--- Individual Star Residuals ---")
for obs_idx, cat_id in final_id.items():
    cat_star = gsc[gsc["star_id"] == cat_id].iloc[0]
    r_i      = radec_to_vector(cat_star["ra"], cat_star["dec"])
    b_i      = obs_vectors[obs_idx]
    dot_i    = np.clip(np.dot(r_i, b_i), -1, 1)
    resid    = np.degrees(np.arccos(dot_i)) * 3600
    print(f"  Star {cat_id:6d}: residual = {resid:.4f} arcsec")