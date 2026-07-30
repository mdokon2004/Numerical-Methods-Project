# Solution of System of Linear Equations using Gauss-Jacobi and Gauss-Seidel Methods

A Streamlit web application built for a university **Numerical Methods**
course project. It solves any n × n system of linear equations `Ax = b`
using two classical stationary iterative methods:

- **Gauss-Jacobi Method**
- **Gauss-Seidel Method**

Everything — matrix size, coefficients, constants, initial guess,
tolerance, and maximum iterations — is entered through the web
interface. No values are hardcoded and no code editing is required.

---

## 1. Project Overview

Iterative methods approximate the solution of a linear system by
repeatedly refining a guess until the change between successive
approximations falls below a chosen tolerance. This project
demonstrates:

- Correct implementation of both methods from first principles
  (no `numpy.linalg.solve` shortcuts inside the solvers).
- Validation of the input system (square matrix, non-zero diagonal,
  diagonal dominance check).
- Full iteration-by-iteration transparency: every intermediate `x`
  vector and error value is recorded and displayed.
- A convergence plot (Error vs. Iteration) on a logarithmic scale.
- Exportable results (CSV) for inclusion in a lab report.

---

## 2. Folder Structure

```
Numerical_Methods_Project/
│── app.py            # Streamlit UI: layout, inputs, results, plots
│── solver.py          # Gauss-Jacobi & Gauss-Seidel algorithms
│── utils.py           # Validation, sample data, DataFrame/CSV helpers
│── requirements.txt   # Python dependencies
│── README.md          # This file
```

**File responsibilities**

| File | Responsibility |
|------|-----------------|
| `solver.py` | Pure numerical logic. Contains `gauss_jacobi()`, `gauss_seidel()`, and a `solve_system()` dispatcher. Each function returns the solution, full iteration history, convergence flag, and execution time. |
| `utils.py` | Input validation (`validate_system`), sample system generator (`load_sample_system`), and conversion helpers between the solver's raw history and a pandas `DataFrame` / CSV bytes. |
| `app.py` | The Streamlit interface: dynamic matrix/vector input grid, sidebar controls, Solve/Reset/Load Sample buttons, metrics, iteration table, and the Matplotlib convergence chart. |

---

## 3. Libraries Used

| Library | Purpose |
|---------|---------|
| [Streamlit](https://streamlit.io/) | Web UI framework |
| [NumPy](https://numpy.org/) | Matrix/vector arithmetic |
| [Pandas](https://pandas.pydata.org/) | Iteration history table and CSV export |
| [Matplotlib](https://matplotlib.org/) | Error vs. Iteration convergence plot |

---

## 4. Installation

1. Make sure Python 3.9+ is installed.
2. (Recommended) Create a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # macOS / Linux
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

---

## 5. Running the Application

From inside the `Numerical_Methods_Project` folder, run:

```bash
streamlit run app.py
```

Streamlit will open the app automatically in your default browser
(typically at `http://localhost:8501`).

---

## 6. Using the App

1. **Choose a method** (Gauss-Jacobi or Gauss-Seidel) from the sidebar.
2. **Set the number of variables** `n` (2 to 10).
3. **Fill in the matrix A**, the **constants b**, and an **initial guess x⁽⁰⁾**
   — or click **📥 Load Sample** to auto-fill a known diagonally
   dominant example.
4. **Set the tolerance and maximum iterations** in the sidebar.
5. Click **▶️ Solve**.
6. Review:
   - Total iterations, final error, execution time, and convergence status
   - The final solution vector
   - The full iteration table (downloadable as CSV)
   - The Error vs. Iteration convergence chart
7. Click **🔄 Reset** at any time to clear all inputs back to an identity
   matrix with zero constants.

If the matrix is **not diagonally dominant**, the app displays a
warning but still allows you to solve the system (convergence is not
guaranteed in that case). If the matrix is **not square** or has a
**zero diagonal entry**, solving is blocked with a clear error message,
since the iteration formulas would require dividing by zero.

---

## 7. How the Algorithms Work

Both methods solve `Ax = b` by isolating each variable on its own
diagonal coefficient and repeatedly substituting the current best
estimate of the other variables.

### 7.1 Gauss-Jacobi Method

For each variable `i`, using **only the previous iteration's** values:

```
x_i^(k+1) = ( b_i - Σ_(j≠i) A[i,j] * x_j^(k) ) / A[i,i]
```

All `n` new values are computed from the same "snapshot" `x^(k)` before
any of them are overwritten, then the whole vector is updated at once.

### 7.2 Gauss-Seidel Method

For each variable `i`, using the **most recently updated** values
available at that point in the sweep:

```
x_i^(k+1) = ( b_i - Σ_(j<i) A[i,j] * x_j^(k+1) - Σ_(j>i) A[i,j] * x_j^(k) ) / A[i,i]
```

Because Gauss-Seidel immediately reuses freshly computed values within
the same sweep, it typically converges faster than Gauss-Jacobi for
the same system.

### 7.3 Stopping Criterion

Both methods stop when either:

- the infinity norm of the change between iterations,
  `max_i |x_i^(k+1) - x_i^(k)|`, falls below the chosen **tolerance**, or
- the **maximum number of iterations** is reached (in which case the
  method is reported as "Not Converged").

### 7.4 Convergence Guarantee

Both methods are guaranteed to converge, for any initial guess, if the
coefficient matrix `A` is **strictly diagonally dominant**:

```
|A[i,i]| > Σ_(j≠i) |A[i,j]|    for every row i
```

This is exactly the check performed by `utils.is_diagonally_dominant()`
before solving.

---

## 8. Notes

- The app supports **any n × n system** (2 ≤ n ≤ 10 by default in the
  UI slider; the underlying solver code itself has no upper limit).
- All computation happens live in the browser session via Streamlit;
  no data is written to disk except the optional CSV download you
  trigger yourself.
- The interface uses Streamlit's own theme variables, so it renders
  correctly in both light and dark mode.
