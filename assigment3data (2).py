import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import os
import kagglehub

# Download dataset and load train.csv
path = kagglehub.dataset_download("abisheksudarshan/customer-segmentation")
df = pd.read_csv(os.path.join(path, "train.csv"))

# Quick inspection
print("\nFirst 5 rows:")
display(df.head())

print("\nShape:", df.shape)

# Print missing values
print("\nMissing values:")
print(df.isnull().sum())

# Split numeric and categorical columns
num = df.select_dtypes(include=['number']).columns
cat = df.select_dtypes(include=['object']).columns

# Fill missing values
df[num] = df[num].fillna(df[num].mean())

for i in cat:
    df[i] = df[i].fillna(df[i].mode()[0])

print("\nMissing values after filling:")
print(df.isnull().sum())

# Drop unused columns
data = df.drop(columns=['ID', 'Segmentation'], errors='ignore')

# Update columns after dropping
num = data.select_dtypes(include=['number']).columns
cat = data.select_dtypes(include=['object']).columns

# Scale numeric + encode categorical
prep = ColumnTransformer([
    ('num', StandardScaler(), num),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat)
])

# Process data
x = prep.fit_transform(data)

print("\nProcessed shape:", x.shape)

# Get column names
cats = prep.named_transformers_['cat'].get_feature_names_out(cat)
cols = num.tolist() + cats.tolist()

# DataFrame version
x_df = pd.DataFrame(x, columns=cols)

# Elbow method
wcss = []

for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(x)
    wcss.append(km.inertia_)


# Plot results
plt.figure(figsize=(10,5))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')

plt.title("Elbow Method")
plt.xlabel("K")
plt.ylabel("WCSS")

plt.grid(True)
plt.show()

# Silhouette score
sil = []

for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    y = km.fit_predict(x)
    sil.append(silhouette_score(x, y))


# Plot results
plt.figure(figsize=(10,5))
plt.plot(range(2, 11), sil, marker='o', linestyle='--')

plt.title("Silhouette Score")
plt.xlabel("K")
plt.ylabel("Score")

plt.grid(True)
plt.show()

# Final KMeans
k = 3

km = KMeans(n_clusters=k, random_state=42, n_init=10)

# Add cluster labels
x_df['k'] = km.fit_predict(x)

print("KMeans applied with K =", k)

# DBSCAN
from sklearn.cluster import DBSCAN

db = DBSCAN(eps=0.5, min_samples=5)  # may need tuning
x_df['db'] = db.fit_predict(x)


# Counts
cnt = x_df['db'].value_counts()
n = cnt.get(-1, 0)  # noise

print("DBSCAN done")
print("clusters:", len(cnt) - (1 if -1 in cnt else 0))
print("noise:", n)


# Plot
plt.figure(figsize=(8,5))
sns.barplot(x=cnt.index, y=cnt.values)

plt.title("DBSCAN clusters")
plt.xlabel("label (-1 = noise)")
plt.ylabel("count")

plt.show()

# Hierarchical (Agglomerative)
from sklearn.cluster import AgglomerativeClustering

hc = AgglomerativeClustering(n_clusters=3)  # same k as KMeans
x_df['h'] = hc.fit_predict(x)

print("Hierarchical done (k=3)")


# Counts
cnt = x_df['h'].value_counts()

print("\nCluster counts:")
display(cnt)


# Plot
plt.figure(figsize=(8,5))
sns.barplot(x=cnt.index, y=cnt.values)

plt.title("Hierarchical clusters")
plt.xlabel("cluster")
plt.ylabel("count")

plt.show()

# Use original data for easier cluster analysis
data = df.drop(columns=['ID', 'Segmentation'], errors='ignore').copy()

# Add KMeans labels
data['k'] = x_df['k']


# Cluster means
print("\nKMeans Cluster Means:")
display(data.groupby('k')[num].mean())


# Cluster modes
print("\nKMeans Cluster Modes:")

for c in sorted(data['k'].unique()):
    print(f"\nCluster {c}:")

    for i in cat:
        val = data[data['k'] == c][i].mode()[0]
        print(f"  {i}: {val}")