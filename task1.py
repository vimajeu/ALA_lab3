import numpy as np

def SVD(matrix, tol=1e-8):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("The object is not a matrix")

    m, n = matrix.shape

    eigen_vals, V = np.linalg.eigh(matrix.T @ matrix)

    order = np.argsort(eigen_vals)[::-1]
    eigen_vals = np.clip(eigen_vals[order], 0, None)
    V = V[:, order]

    sing_nums = np.sqrt(eigen_vals)

    r = int(np.sum(sing_nums > tol * sing_nums[0])) if sing_nums[0] > 0 else 0
    r = min(r, m, n)
    U = np.zeros((m, m))
    if r == 0:
        U = np.eye(m)
    else:
        U[:, :r] = matrix @ V[:, :r] / sing_nums[:r]
        if r < m:
            Q, _ = np.linalg.qr(U[:, :r], mode='complete')
            U[:, r:] = Q[:, r:]

    S = np.zeros((m, n))
    k = min(m, n)
    np.fill_diagonal(S, sing_nums[:k])

    return U, S, V.T