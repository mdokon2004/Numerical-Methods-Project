"""
utils.py

Helper / utility functions supporting the Streamlit application:

    - Matrix validation (square shape, zero diagonal, diagonal dominance)
    - Sample system loader (for the "Load Sample" button)
    - Iteration-history -> pandas DataFrame conversion
    - CSV export helper

Author: Generated for a Numerical Methods university project.
"""

import numpy as np
import pandas as pd


def is_square_matrix(A):
    """Return True if A is a square 2D matrix."""
    return A.ndim == 2 and A.shape[0] == A.shape[1]


def has_zero_diagonal(A):
    """Return True if any diagonal element of A is (numerically) zero."""
    return bool(np.any(np.isclose(np.diag(A), 0.0)))


def is_diagonally_dominant(A):
    """
    Check strict row diagonal dominance:

        |A[i,i]| > sum(|A[i,j]| for j != i)   for every row i

    Returns
    -------
    bool : True if every row satisfies strict diagonal dominance.
    """
    n = A.shape[0]
    for i in range(n):
        diagonal = abs(A[i, i])
        off_diagonal_sum = sum(abs(A[i, j]) for j in range(n) if j != i)
        if diagonal <= off_diagonal_sum:
            return False
    return True


def validate_system(A, b):
    """
    Run all validation checks required before solving a linear system.

    Hard errors (returned in 'errors') block solving entirely because the
    method is mathematically undefined (e.g. division by a zero pivot).
    Soft warnings (returned in 'warnings') do not block solving, but the
    user is informed that convergence is not guaranteed.

    Parameters
    ----------
    A : np.ndarray
    b : np.ndarray

    Returns
    -------
    dict with keys:
        'valid'    : bool  -> False only when solving must be blocked
        'errors'   : list[str]
        'warnings' : list[str]
    """
    errors = []
    warnings = []

    if not is_square_matrix(A):
        errors.append(
            f"Matrix must be square. Got shape {A.shape[0]} x {A.shape[1]}."
        )
        return {"valid": False, "errors": errors, "warnings": warnings}

    if A.shape[0] != b.shape[0]:
        errors.append(
            "The constants vector length must match the matrix dimension."
        )
        return {"valid": False, "errors": errors, "warnings": warnings}

    if has_zero_diagonal(A):
        errors.append(
            "The matrix has a zero (or near-zero) diagonal element. "
            "Gauss-Jacobi and Gauss-Seidel cannot divide by this pivot. "
            "Try reordering the equations so no diagonal entry is zero."
        )
        return {"valid": False, "errors": errors, "warnings": warnings}

    if not is_diagonally_dominant(A):
        warnings.append(
            "The coefficient matrix is NOT strictly diagonally dominant. "
            "Gauss-Jacobi and Gauss-Seidel are not guaranteed to converge "
            "for this system. The solver will still run, but the result "
            "may diverge or oscillate."
        )

    return {"valid": True, "errors": errors, "warnings": warnings}


def load_sample_system(size=3):
    """
    Return a well-known, strictly diagonally dominant sample system for
    quick demonstration via the "Load Sample" button.

    Parameters
    ----------
    size : int
        Number of equations/variables. 3 and 4 return textbook examples;
        any other size returns a generated diagonally dominant system.

    Returns
    -------
    tuple (A, b, x0) of np.ndarray
    """
    if size == 3:
        A = np.array([
            [10.0, -1.0, 2.0],
            [-1.0, 11.0, -1.0],
            [2.0, -1.0, 10.0],
        ])
        b = np.array([6.0, 25.0, -11.0])
    elif size == 4:
        A = np.array([
            [10.0, -1.0, 2.0, 0.0],
            [-1.0, 11.0, -1.0, 3.0],
            [2.0, -1.0, 10.0, -1.0],
            [0.0, 3.0, -1.0, 8.0],
        ])
        b = np.array([6.0, 25.0, -11.0, 15.0])
    else:
        # Generate a generic strictly diagonally dominant matrix of the
        # requested size using a fixed seed for reproducibility.
        rng = np.random.default_rng(42)
        A = rng.uniform(-2, 2, size=(size, size))
        for i in range(size):
            row_sum = np.sum(np.abs(A[i])) - abs(A[i, i])
            A[i, i] = row_sum + rng.uniform(5, 10)
        b = rng.uniform(-10, 10, size=size)

    x0 = np.zeros(size)
    return A, b, x0


def history_to_dataframe(history, n_vars):
    """
    Convert a solver's iteration history (list of dicts) into a tidy
    pandas DataFrame suitable for on-screen display and CSV export.

    Columns produced: Iteration, x1, x2, ..., xn, Error

    Parameters
    ----------
    history : list[dict]
        Each dict has keys "iteration", "x" (list of floats), "error".
    n_vars : int
        Number of variables (used to name the xN columns).

    Returns
    -------
    pandas.DataFrame
    """
    rows = []
    for entry in history:
        row = {"Iteration": entry["iteration"]}
        for idx in range(n_vars):
            row[f"x{idx + 1}"] = entry["x"][idx]
        row["Error"] = entry["error"]
        rows.append(row)

    return pd.DataFrame(rows)


def dataframe_to_csv_bytes(df):
    """Convert a DataFrame to UTF-8 encoded CSV bytes for st.download_button."""
    return df.to_csv(index=False).encode("utf-8")


def format_solution_text(solution, n_vars):
    """Return a human-readable multi-line string of the final solution."""
    lines = [f"x{i + 1} = {solution[i]:.6f}" for i in range(n_vars)]
    return "\n".join(lines)
