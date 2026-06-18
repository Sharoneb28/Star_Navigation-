import pandas as pd
import numpy as np
from collections import defaultdict, Counter
from itertools import combinations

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
# Build per-pair candidate sets
# --------------------------------------------------
print("Building pair candidates...")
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

print(f"Valid observed pairs with candidates: {len(pair_candidates)}")

# --------------------------------------------------
# Triangle voting (fast set-intersection version)
# --------------------------------------------------
print("Running triangle voting...")
votes        = defaultdict(Counter)
triple_count = 0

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
                    triple_count    += 1

print(f"Consistent triangles found: {triple_count}")

# --------------------------------------------------
# Cross-validation: each catalog star assigned once only
# --------------------------------------------------
print("Running cross-validation...")
assigned = {}   # catalog_star -> (obs_idx, votes)
final_id = {}   # obs_idx -> catalog_star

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
            # Current star has stronger claim
            del final_id[prev_obs]
            assigned[best_star] = (obs_idx, best_v)
            final_id[obs_idx]   = best_star
        # else discard current, keep previous
    else:
        assigned[best_star] = (obs_idx, best_v)
        final_id[obs_idx]   = best_star

# --------------------------------------------------
# Final identification
# --------------------------------------------------
print("\nStar Identification Results")
print("-" * 60)

identified = 0
discarded  = 0

for obs_idx in range(n_obs):
    true_id = int(observed.iloc[obs_idx]["star_id"])

    if obs_idx not in final_id:
        if votes[obs_idx]:
            top2              = votes[obs_idx].most_common(2)
            best_star, best_v = top2[0]
            second_v          = top2[1][1] if len(top2) > 1 else 0
            gap               = best_v - second_v
            reason = "low votes" if best_v < THRESHOLD else "low confidence"
            print(f"Observed star {obs_idx:2d} (true={true_id:6d}) "
                  f"→ Catalog star {best_star:6d}  "
                  f"votes: {best_v:3d}  gap: {gap:3d}  "
                  f"✗ DISCARDED ({reason})")
        else:
            print(f"Observed star {obs_idx:2d} (true={true_id:6d}) "
                  f"→ votes:  0   gap:  0   "
                  f"✗ DISCARDED (noise)")
        discarded += 1
        continue

    best_star = final_id[obs_idx]
    best_v    = votes[obs_idx][best_star]
    top2      = votes[obs_idx].most_common(2)
    second_v  = top2[1][1] if len(top2) > 1 else 0
    gap       = best_v - second_v
    correct   = "✓" if best_star == true_id else "✗ WRONG"

    print(f"Observed star {obs_idx:2d} (true={true_id:6d}) "
          f"→ Catalog star {best_star:6d}  "
          f"votes: {best_v:3d}  gap: {gap:3d}  "
          f"{correct} IDENTIFIED")
    identified += 1

print("-" * 60)
print(f"Identified : {identified}")
print(f"Discarded  : {discarded}")
print(f"Total      : {n_obs}")