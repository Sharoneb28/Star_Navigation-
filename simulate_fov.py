import pandas as pd
import numpy as np
from itertools import combinations

# -------------------------------------
# Load Guide Star Catalog
# -------------------------------------
gsc = pd.read_csv("gsc.csv")
HALF_FOV = 3.0

# Convert catalog to unit vectors once
ra_cat  = np.radians(gsc["ra"].values)
dec_cat = np.radians(gsc["dec"].values)
star_vectors = np.column_stack((
    np.cos(dec_cat) * np.cos(ra_cat),
    np.cos(dec_cat) * np.sin(ra_cat),
    np.sin(dec_cat)
))

def count_valid_pairs(obs_df):
    """Count how many observed pairs fall in 2-5 deg range."""
    ra  = np.radians(obs_df["ra"].values)
    dec = np.radians(obs_df["dec"].values)
    vecs = np.column_stack((
        np.cos(dec)*np.cos(ra),
        np.cos(dec)*np.sin(ra),
        np.sin(dec)
    ))
    count = 0
    for i, j in combinations(range(len(obs_df)), 2):
        dot   = np.clip(np.dot(vecs[i], vecs[j]), -1, 1)
        angle = np.degrees(np.arccos(dot))
        if 2.0 <= angle <= 5.0:
            count += 1
    return count

# -------------------------------------
# Keep trying boresights until we get
# enough valid pairs
# -------------------------------------
MIN_VALID_PAIRS = 5   # need at least 5 pairs in 2-5 deg range
MIN_REAL_STARS  = 4   # need at least 4 real stars

attempt = 0
while True:
    attempt += 1

    boresight_ra  = np.random.uniform(0, 360)
    boresight_dec = np.random.uniform(-90, 90)

    ra0, dec0 = np.radians(boresight_ra), np.radians(boresight_dec)
    bore_vec  = np.array([
        np.cos(dec0) * np.cos(ra0),
        np.cos(dec0) * np.sin(ra0),
        np.sin(dec0)
    ])

    dots   = np.clip(star_vectors @ bore_vec, -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))

    real_stars = gsc[angles <= HALF_FOV].copy()

    if len(real_stars) < MIN_REAL_STARS:
        continue

    # Quick check: any pairs in 2-5 deg range?
    valid_pairs = count_valid_pairs(real_stars)
    if valid_pairs >= MIN_VALID_PAIRS:
        print(f"Good boresight found after {attempt} attempt(s)")
        break

# -------------------------------------
# Add fake/noise stars
# -------------------------------------
num_fake = np.random.randint(2, 4)
fake_stars_list = []
while len(fake_stars_list) < num_fake:
    f_ra  = np.random.uniform(boresight_ra - HALF_FOV, boresight_ra + HALF_FOV)
    f_dec = np.random.uniform(boresight_dec - HALF_FOV, boresight_dec + HALF_FOV)
    f_ra_r, f_dec_r = np.radians(f_ra), np.radians(f_dec)
    fvec = np.array([
        np.cos(f_dec_r) * np.cos(f_ra_r),
        np.cos(f_dec_r) * np.sin(f_ra_r),
        np.sin(f_dec_r)
    ])
    if np.degrees(np.arccos(np.clip(np.dot(fvec, bore_vec), -1, 1))) <= HALF_FOV:
        fake_stars_list.append([f_ra, f_dec])

fake_stars = pd.DataFrame(fake_stars_list, columns=["ra", "dec"])
fake_stars.insert(0, "star_id", -1)

# -------------------------------------
# Combine
# -------------------------------------
observed_stars = pd.concat(
    [real_stars[["star_id", "ra", "dec"]], fake_stars],
    ignore_index=True
)

# -------------------------------------
# Output
# -------------------------------------
print(f"Boresight: RA  = {boresight_ra:.2f} deg")
print(f"Boresight: Dec = {boresight_dec:.2f} deg")
print(f"\nReal stars in FOV : {len(real_stars)}")
print(f"Fake/noise stars  : {num_fake}")
print(f"Total observed    : {len(observed_stars)}")
print(f"Valid pairs (2-5 deg): {valid_pairs}")
print("\nFirst few observed stars:")
print(observed_stars.head())

observed_stars.to_csv("observed_stars.csv", index=False)
print("\nobserved_stars.csv saved successfully.")