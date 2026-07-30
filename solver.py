"""
solver.py

Core numerical solvers for systems of linear equations.

Implements two classical stationary iterative methods:
    1. Gauss-Jacobi Method
    2. Gauss-Seidel Method

Both solvers are implemented from first principles (no library
"solve" calls) so the iterative mathematics is transparent and
verifiable, as required for a Numerical Methods course project.

Each solver returns a structured dictionary containing:
    - the final solution vector
    - the full iteration history (values + error at every step)
    - the number of iterations performed
    - whether the method converged within the given tolerance
    - the wall-clock execution time

Author: Generated for a Numerical Methods university project.
"""

import time
import numpy as np


def _validate_dimensions(A, b, x0):
    """
    Internal helper: verify that A, b, x0 have compatible shapes.

    Raises
    ------
    ValueError if dimensions are inconsistent.
    """
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be square.")
    if b.shape[0] != n:
        raise ValueError("Constants vector b must have length n.")
    if x0.shape[0] != n:
        raise ValueError("Initial guess x0 must have length n.")


def gauss_jacobi(A, b, x0, tol=1e-6, max_iter=100):
    """
    Solve the linear system Ax = b using the Gauss-Jacobi iterative method.

    The Gauss-Jacobi update formula for each variable i at iteration k+1 is:

        x_i^(k+1) = ( b_i - sum_{j != i} A[i,j] * x_j^(k) ) / A[i,i]

    All updates within an iteration use ONLY values from the previous
    iteration (k), which is the defining property of the Jacobi method.

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
        Coefficient matrix.
    b : np.ndarray, shape (n,)
        Right-hand side (constants) vector.
    x0 : np.ndarray, shape (n,)
        Initial guess vector.
    tol : float
        Stopping tolerance. Iteration stops when the infinity norm of
        (x_new - x_old) is smaller than tol.
    max_iter : int
        Maximum number of iterations allowed.

    Returns
    -------
    dict
        {
            "solution": np.ndarray,       final approximate solution
            "history": list[dict],        per-iteration record with
                                           keys "iteration", "x", "error"
            "iterations": int,            iterations actually performed
            "converged": bool,
            "execution_time": float,      seconds
            "error_history": list[float],
        }
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x0 = np.array(x0, dtype=float)
    _validate_dimensions(A, b, x0)

    start_time = time.perf_counter()

    n = A.shape[0]
    x_old = x0.copy()
    x_new = np.zeros(n, dtype=float)

    history = []
    error_history = []
    converged = False
    iterations_done = 0

    for k in range(1, max_iter + 1):
        for i in range(n):
            sigma = 0.0
            for j in range(n):
                if j != i:
                    sigma += A[i, j] * x_old[j]
            x_new[i] = (b[i] - sigma) / A[i, i]

        error = float(np.max(np.abs(x_new - x_old)))
        iterations_done = k

        history.append({
            "iteration": k,
            "x": x_new.copy().tolist(),
            "error": error,
        })
        error_history.append(error)

        x_old = x_new.copy()

        if error < tol:
            converged = True
            break

    execution_time = time.perf_counter() - start_time

    return {
        "solution": x_new.copy(),
        "history": history,
        "iterations": iterations_done,
        "converged": converged,
        "execution_time": execution_time,
        "error_history": error_history,
    }


def gauss_seidel(A, b, x0, tol=1e-6, max_iter=100):
    """
    Solve the linear system Ax = b using the Gauss-Seidel iterative method.

    The Gauss-Seidel update formula for each variable i at iteration k+1 is:

        x_i^(k+1) = ( b_i - sum_{j<i} A[i,j]*x_j^(k+1)
                          - sum_{j>i} A[i,j]*x_j^(k) ) / A[i,i]

    Unlike Gauss-Jacobi, each variable is updated in place immediately,
    so later variables in the same sweep already use the newest values
    of earlier variables. This typically accelerates convergence.

    Parameters and return structure are identical to gauss_jacobi().
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x0 = np.array(x0, dtype=float)
    _validate_dimensions(A, b, x0)

    start_time = time.perf_counter()

    n = A.shape[0]
    x = x0.copy()

    history = []
    error_history = []
    converged = False
    iterations_done = 0

    for k in range(1, max_iter + 1):
        x_old = x.copy()

        for i in range(n):
            sigma = 0.0
            for j in range(n):
                if j != i:
                    sigma += A[i, j] * x[j]
            x[i] = (b[i] - sigma) / A[i, i]

        error = float(np.max(np.abs(x - x_old)))
        iterations_done = k

        history.append({
            "iteration": k,
            "x": x.copy().tolist(),
            "error": error,
        })
        error_history.append(error)

        if error < tol:
            converged = True
            break

    execution_time = time.perf_counter() - start_time

    return {
        "solution": x.copy(),
        "history": history,
        "iterations": iterations_done,
        "converged": converged,
        "execution_time": execution_time,
        "error_history": error_history,
    }


def solve_system(method, A, b, x0, tol=1e-6, max_iter=100):
    """
    Dispatch helper that runs the requested method.

    Parameters
    ----------
    method : str
        Either "Gauss-Jacobi" or "Gauss-Seidel".

    Returns
    -------
    dict : same structure as gauss_jacobi()/gauss_seidel().

    Raises
    ------
    ValueError if an unknown method name is given.
    """
    if method == "Gauss-Jacobi":
        return gauss_jacobi(A, b, x0, tol, max_iter)
    elif method == "Gauss-Seidel":
        return gauss_seidel(A, b, x0, tol, max_iter)
    else:
        raise ValueError(f"Unknown method: {method}")
