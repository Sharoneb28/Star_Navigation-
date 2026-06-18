import pandas as pd

# Load the 2MASS catalog
data = pd.read_csv("2mass_stars.csv")

# Keep only stars with 1.5 < J < 5.0
gsc = data[(data["j_m"] > 1.5) & (data["j_m"] < 5.0)]

# Reset index and assign unique star IDs
gsc = gsc.reset_index(drop=True)
gsc["star_id"] = gsc.index

# Keep only required columns
gsc = gsc[["star_id", "ra", "dec", "j_m"]]

# Save the Guide Star Catalog
gsc.to_csv("gsc.csv", index=False)

# Display statistics
print("Guide Star Catalog Created Successfully")
print("Number of stars:", len(gsc))
print("RA range:", gsc["ra"].min(), "to", gsc["ra"].max())
print("Dec range:", gsc["dec"].min(), "to", gsc["dec"].max())
print("J magnitude range:", gsc["j_m"].min(), "to", gsc["j_m"].max())

print(gsc.head())