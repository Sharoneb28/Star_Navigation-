import pandas as pd
import numpy as np

print("Loading pair database...")

# Load pair database
pair_db = pd.read_csv("pair_db.csv")

# Extract angle column
y = pair_db["angle_deg"].values

# Number of entries
n = len(y)

print("Number of pairs:", n)

# Sort angles
I = np.argsort(y)
s = y[I]

# K-vector parameters
y_min = s[0]
y_max = s[-1]

eps = 2.22e-16
xi = eps * max(abs(y_min), abs(y_max))

m = (y_max - y_min + 2 * xi) / (n - 1)
q = y_min - m - xi

print("Building K-vector...")

# i = 1 to n
i = np.arange(1, n + 1)

# z(i)
z = m * i + q

# k(i)
k = np.searchsorted(s, z, side='right')

# Save everything needed later
np.savez(
    "kvector.npz",
    s=s,
    I=I,
    k=k,
    m=m,
    q=q
)

print("\nK-vector built successfully!")
print("n =", n)
print("m =", m)
print("q =", q)
print("k[0] =", k[0])
print("k[-1] =", k[-1])

print("y_min =", y_min)
print("y_max =", y_max)
print("s[0] =", s[0], "(should match y_min)")
print("s[-1] =", s[-1], "(should match y_max)")