import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse.linalg import svds

df = pd.read_csv("ml-latest-small/ratings.csv")
movies = pd.read_csv("ml-latest-small/movies.csv")

ratings_matrix = df.pivot(index='userId', columns='movieId', values='rating')
ratings_matrix = ratings_matrix.dropna(thresh=20, axis=0)
ratings_matrix = ratings_matrix.dropna(thresh=20, axis=1)
print(ratings_matrix.shape)

known = ratings_matrix.notna().values
R = ratings_matrix.fillna(2.5).values
user_mean = R.mean(axis=1)
R_demeaned = R - user_mean.reshape(-1, 1)

def predict(k):
    U, sigma, Vt = svds(R_demeaned, k=k)
    return U @ np.diag(sigma) @ Vt + user_mean.reshape(-1, 1)

orig = ratings_matrix.values
ks = [2, 3, 5, 10, 20, 50, 100]
rmse = []
for k in ks:
    P = predict(k)
    err = np.sqrt(np.mean((P[known] - orig[known]) ** 2))
    rmse.append(err)
    print(f"k={k:3d}  RMSE={err:.4f}")

plt.plot(ks, rmse, marker='o')
plt.xlabel("k"); plt.ylabel("RMSE на відомих оцінках")
plt.show()

k = 20
all_pred = predict(k)
preds_df = pd.DataFrame(all_pred, columns=ratings_matrix.columns, index=ratings_matrix.index)

only_pred = preds_df.where(ratings_matrix.isna())
print(only_pred.iloc[:10, :10])

def recommend(user_id, n=10):
    top = only_pred.loc[user_id].dropna().sort_values(ascending=False).head(n)
    result = movies.set_index('movieId').loc[top.index, ['title', 'genres']].copy()
    result['predicted'] = top.values.round(2)
    return result.reset_index(drop=True)

print(recommend(1))