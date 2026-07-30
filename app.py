"""
app.py

Streamlit web application for:
    "Solution of System of Linear Equations using
     Gauss-Jacobi Method and Gauss-Seidel Method"

A university Numerical Methods project. Every input (matrix size,
coefficients, constants, initial guess, tolerance, iterations, method)
is supplied through the UI -- nothing is hardcoded.

Run with:
    streamlit run app.py

Author: Generated for a Numerical Methods university project.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from solver import solve_system
from utils import (
    validate_system,
    load_sample_system,
    history_to_dataframe,
    dataframe_to_csv_bytes,
    format_solution_text,
)

# --------------------------------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Gauss-Jacobi & Gauss-Seidel Solver",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# CUSTOM CSS (works in both light and dark Streamlit themes because it
# only styles spacing/borders/accents and relies on Streamlit's own
# theme-aware background/text colors instead of hardcoded white/black)
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
        letter-spacing: -0.5px;
    }
    .sub-title {
        font-size: 1.05rem;
        opacity: 0.75;
        margin-bottom: 1.5rem;
    }
    .section-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        text-align: center;
    }
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------------------------------
if "n" not in st.session_state:
    st.session_state.n = 3

if "results" not in st.session_state:
    st.session_state.results = None


def init_default_cells(n):
    """Ensure every matrix/vector widget key has a default value for size n."""
    for i in range(n):
        for j in range(n):
            key = f"A_{i}_{j}"
            if key not in st.session_state:
                st.session_state[key] = 1.0 if i == j else 0.0
        if f"b_{i}" not in st.session_state:
            st.session_state[f"b_{i}"] = 0.0
        if f"x0_{i}" not in st.session_state:
            st.session_state[f"x0_{i}"] = 0.0


def set_system_values(A, b, x0):
    """Write A, b, x0 values directly into session_state widget keys."""
    n = A.shape[0]
    for i in range(n):
        for j in range(n):
            st.session_state[f"A_{i}_{j}"] = float(A[i, j])
        st.session_state[f"b_{i}"] = float(b[i])
        st.session_state[f"x0_{i}"] = float(x0[i])


def read_system_values(n):
    """Read A, b, x0 back from session_state widget keys as numpy arrays."""
    A = np.zeros((n, n))
    b = np.zeros(n)
    x0 = np.zeros(n)
    for i in range(n):
        for j in range(n):
            A[i, j] = st.session_state.get(f"A_{i}_{j}", 0.0)
        b[i] = st.session_state.get(f"b_{i}", 0.0)
        x0[i] = st.session_state.get(f"x0_{i}", 0.0)
    return A, b, x0


# --------------------------------------------------------------------------
# HEADER
# --------------------------------------------------------------------------
st.markdown(
    '<div class="main-title">📐 Gauss-Jacobi &amp; Gauss-Seidel Solver</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Numerical solution of systems of linear '
    "equations using iterative stationary methods</div>",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    method = st.selectbox(
        "Numerical Method",
        options=["Gauss-Jacobi", "Gauss-Seidel"],
        help="Choose which iterative method solves the system.",
    )

    n_input = st.number_input(
        "Number of Variables (n)",
        min_value=2,
        max_value=10,
        value=st.session_state.n,
        step=1,
        help="The system will be an n x n matrix with n unknowns.",
    )
    if n_input != st.session_state.n:
        st.session_state.n = int(n_input)
        st.session_state.results = None
        st.rerun()

    tol = st.number_input(
        "Tolerance",
        min_value=1e-12,
        max_value=1.0,
        value=1e-6,
        step=1e-6,
        format="%.10f",
        help="Iteration stops when max|x_new - x_old| falls below this value.",
    )

    max_iter = st.number_input(
        "Maximum Iterations",
        min_value=1,
        max_value=10000,
        value=100,
        step=1,
        help="Upper bound on the number of iterations to attempt.",
    )

    st.divider()
    st.subheader("Quick Actions")

    col_a, col_b = st.columns(2)
    with col_a:
        solve_clicked = st.button("▶️ Solve", use_container_width=True, type="primary")
    with col_b:
        reset_clicked = st.button("🔄 Reset", use_container_width=True)

    sample_clicked = st.button("📥 Load Sample", use_container_width=True)

    with st.expander("ℹ️ Help / How it works"):
        st.markdown(
            """
**Gauss-Jacobi Method**
Every variable is updated using only the values from the *previous*
iteration:

x_i^(k+1) = ( b_i − Σ_(j≠i) A[i,j]·x_j^(k) ) / A[i,i]

**Gauss-Seidel Method**
Each variable is updated *immediately*, so later variables in the same
sweep already use the freshly updated earlier values:

x_i^(k+1) = ( b_i − Σ_(j<i) A[i,j]·x_j^(k+1) − Σ_(j>i) A[i,j]·x_j^(k) ) / A[i,i]

**Convergence**
Both methods are guaranteed to converge if the coefficient matrix is
strictly diagonally dominant, i.e. for every row:
|A[i,i]| > Σ_(j≠i) |A[i,j]|

If this condition fails, the methods may still converge in practice,
but it is not guaranteed — the app will warn you and let you proceed.
            """
        )

# Ensure widget defaults exist for the current size before rendering inputs.
init_default_cells(st.session_state.n)
n = st.session_state.n

# --------------------------------------------------------------------------
# HANDLE SIDEBAR BUTTON ACTIONS
# --------------------------------------------------------------------------
if reset_clicked:
    for i in range(n):
        for j in range(n):
            st.session_state[f"A_{i}_{j}"] = 1.0 if i == j else 0.0
        st.session_state[f"b_{i}"] = 0.0
        st.session_state[f"x0_{i}"] = 0.0
    st.session_state.results = None
    st.rerun()

if sample_clicked:
    A_s, b_s, x0_s = load_sample_system(n)
    set_system_values(A_s, b_s, x0_s)
    st.session_state.results = None
    st.rerun()

# --------------------------------------------------------------------------
# INPUT SECTION: MATRIX A, VECTOR b, INITIAL GUESS x0
# --------------------------------------------------------------------------
st.markdown("### 🧮 System Definition")

input_col, guess_col = st.columns([2.4, 1])

with input_col:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(f"**Coefficient Matrix A ({n} × {n}) and Constants b**")

    for i in range(n):
        row_cols = st.columns(n + 1)
        for j in range(n):
            with row_cols[j]:
                st.number_input(
                    f"A[{i+1}][{j+1}]",
                    key=f"A_{i}_{j}",
                    format="%.4f",
                    label_visibility="collapsed" if (i > 0) else "visible",
                )
        with row_cols[n]:
            st.number_input(
                f"b[{i+1}]",
                key=f"b_{i}",
                format="%.4f",
                label_visibility="collapsed" if (i > 0) else "visible",
            )
    st.markdown("</div>", unsafe_allow_html=True)

with guess_col:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("**Initial Guess x⁽⁰⁾**")
    for i in range(n):
        st.number_input(
            f"x0[{i+1}]",
            key=f"x0_{i}",
            format="%.4f",
        )
    st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# SOLVE ACTION
# --------------------------------------------------------------------------
if solve_clicked:
    A, b, x0 = read_system_values(n)

    validation = validate_system(A, b)

    if not validation["valid"]:
        for err in validation["errors"]:
            st.error(f"❌ {err}")
        st.session_state.results = None
    else:
        for warn in validation["warnings"]:
            st.warning(f"⚠️ {warn}")

        try:
            result = solve_system(method, A, b, x0, tol=tol, max_iter=int(max_iter))
            st.session_state.results = {
                "result": result,
                "method": method,
                "n": n,
                "A": A,
                "b": b,
                "x0": x0,
                "tol": tol,
                "max_iter": int(max_iter),
            }
            if result["converged"]:
                st.success(
                    f"✅ {method} converged in {result['iterations']} "
                    f"iteration(s)."
                )
            else:
                st.warning(
                    f"⚠️ {method} did NOT converge within "
                    f"{result['iterations']} iteration(s). "
                    "Try increasing max iterations or check diagonal "
                    "dominance."
                )
        except ZeroDivisionError:
            st.error("❌ Division by zero encountered on a diagonal pivot.")
            st.session_state.results = None
        except Exception as exc:  # noqa: BLE001 - surface any solver error to the user
            st.error(f"❌ An unexpected error occurred while solving: {exc}")
            st.session_state.results = None

# --------------------------------------------------------------------------
# RESULTS SECTION
# --------------------------------------------------------------------------
if st.session_state.results is not None:
    data = st.session_state.results
    result = data["result"]
    n_res = data["n"]

    st.markdown("---")
    st.markdown("### 📊 Results")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Iterations", result["iterations"])
        st.markdown("</div>", unsafe_allow_html=True)
    with m2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Final Error", f"{result['error_history'][-1]:.2e}")
        st.markdown("</div>", unsafe_allow_html=True)
    with m3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Execution Time", f"{result['execution_time'] * 1000:.3f} ms")
        st.markdown("</div>", unsafe_allow_html=True)
    with m4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        status = "Converged ✅" if result["converged"] else "Not Converged ⚠️"
        st.metric("Status", status)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("#### 🔎 Final Solution")
    st.code(format_solution_text(result["solution"], n_res), language="text")

    st.markdown("#### 📋 Iteration History")
    df = history_to_dataframe(result["history"], n_res)
    st.dataframe(df, use_container_width=True, height=320)

    csv_bytes = dataframe_to_csv_bytes(df)
    st.download_button(
        label="⬇️ Download Iteration History as CSV",
        data=csv_bytes,
        file_name=f"{data['method'].lower().replace(' ', '_')}_iterations.csv",
        mime="text/csv",
    )

    st.markdown("#### 📈 Error vs Iteration")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        df["Iteration"],
        df["Error"],
        marker="o",
        linewidth=2,
        markersize=4,
    )
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Error (log scale)")
    ax.set_title(f"Convergence of {data['method']}")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    st.pyplot(fig)

else:
    st.info(
        "Fill in the matrix, constants, and initial guess above, then "
        "click **▶️ Solve** in the sidebar to see results."
    )

# --------------------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Numerical Methods Course Project — Gauss-Jacobi & Gauss-Seidel "
    "Iterative Solvers | Built with Streamlit, NumPy, Pandas & Matplotlib"
)
