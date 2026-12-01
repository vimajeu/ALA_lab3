import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse.linalg import svds

df = pd.read_csv("ml-latest-small/ratings.csv")
movies = pd.read_csv("ml-latest-small/movies.csv")

ratings_matrix = df.pivot(index='userId', columns='movieId', values='rating')

print(ratings_matrix.shape)
print(df['rating'].describe())
print(ratings_matrix.isna().mean().mean())

ratings_matrix = ratings_matrix.dropna(thresh=100, axis=0)
ratings_matrix = ratings_matrix.dropna(thresh=40, axis=1)

print("після фільтрації:", ratings_matrix.shape)

global_mean = df['rating'].mean()
fill_variants = {
    "zero":        ratings_matrix.fillna(0),
    "scale_mid":   ratings_matrix.fillna(2.5),
    "global_mean": ratings_matrix.fillna(global_mean),
}

def run_svd(filled, k=3):
    R = filled.values
    mean = R.mean(axis=1)
    R_dem = R - mean.reshape(-1, 1)
    U, sigma, Vt = svds(R_dem, k=k)
    return U, sigma, Vt

n = 20
fig = plt.figure(figsize=(16, 4))
for i, (name, filled) in enumerate(fill_variants.items(), start=1):
    U, sigma, Vt = run_svd(filled)
    ax = fig.add_subplot(1, len(fill_variants), i, projection='3d')
    ax.scatter(U[:n, 0], U[:n, 1], U[:n, 2], c=np.arange(n), cmap='viridis')
    ax.set_title(name)
plt.show()

U, sigma, Vt = run_svd(fill_variants["scale_mid"])
V = Vt.T

titles = movies.set_index('movieId').loc[ratings_matrix.columns, 'title'].values

m = 20
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(projection='3d')
ax.scatter(V[:m, 0], V[:m, 1], V[:m, 2], c=np.arange(m), cmap='viridis', s=40)
for i in range(m):
    ax.text(V[i, 0], V[i, 1], V[i, 2], titles[i][:22], fontsize=7)
ax.set_title("Films")
plt.show()