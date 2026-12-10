"""Compute the least-squares solution and residual for Exercise 3."""
import numpy as np


if __name__ == "__main__":
    A = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    b = np.array([5, 11, 18, 23])
    x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    residual = b - A @ x
    print("x =", x)
    print("e =", residual)
    print("Sum of squared residuals =", residual @ residual)
