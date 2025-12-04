import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
from scipy.optimize import root_scalar

# ----------------------------
# Parameters (your choices)
# ----------------------------
# weights: row = target, col = source
w_00 = w_11 = 1.6
w_01 = w_10 = 1.4
w_02 = w_12 = -1.3
w_20 = w_21 = 1.2
w_22 = 0.0
beta = 8.0   
theta = 0.5
I_0 = I_1 = 0.50
I_2 = 0.33

# convenient aliases
def sigmoid(x): 
    return 1.0 / (1.0 + np.exp(-beta*(x - theta)))

# fast inhibitory rate r2(r0, r1) because w_22 = 0
def r2_fast(r0, r1):
    drive_I = w_20*r0 + w_21*r1 + I_2
    return sigmoid(drive_I)

# E0 nullcline condition G0(r0, r1) = 0  (i.e. dE0/dt = 0)
def G0(r0, r1):
    r2 = r2_fast(r0, r1)
    inp0 = w_00*r0 + w_01*r1 + w_02*r2 + I_0
    return -r0 + sigmoid(inp0)

# E1 nullcline condition G1(r0, r1) = 0  (i.e. dE1/dt = 0)
def G1(r0, r1):
    r2 = r2_fast(r0, r1)
    inp1 = w_10*r0 + w_11*r1 + w_12*r2 + I_1
    return -r1 + sigmoid(inp1)

# ---------------------------------------------------
# Method A (robust): plot nullclines as zero contours
# ---------------------------------------------------
def plot_contours(ax, n=401):
    grid = np.linspace(0.0, 1.0, n)
    R0, R1 = np.meshgrid(grid, grid, indexing='xy')
    G0grid = G0(R0, R1)
    G1grid = G1(R0, R1)

    c1 = ax.contour(R0, R1, G0grid, levels=[0.0], linestyles='solid', linewidths=2, colors='C0')
    c2 = ax.contour(R0, R1, G1grid, levels=[0.0], linestyles='dashed', linewidths=2, colors='C1')
    ax.set_title("Nullclines (zero contours)")
    return c1, c2

# ----------------------------------------------------------------
# Method B (1D continuation): solve for r0(r1) and r1(r0) with
# Newton + brentq fallback, carrying previous root as next guess
# ----------------------------------------------------------------
def solve_nullcline0_curve(r1_grid, x0=0.5, maxiter=30):
    """For each r1 in grid, solve G0(r0, r1)=0 for r0 in [0,1].
       Returns array of r0 (NaN where no root in [0,1])."""
    r0_vals = np.full_like(r1_grid, np.nan, dtype=float)

    for i, r1 in enumerate(r1_grid):
        f = lambda r0: G0(r0, r1)
        # Try Newton with continuation
        try:
            r = optimize.newton(f, x0=x0, maxiter=maxiter)
            if 0.0 <= r <= 1.0:
                r0_vals[i] = r
                x0 = r    # continue from here
                continue
        except Exception:
            pass
        # Fallback to bracketing if sign change exists
        f0, f1 = f(0.0), f(1.0)
        if np.isfinite(f0) and np.isfinite(f1) and (f0 * f1 < 0):
            r = root_scalar(f, bracket=[0.0, 1.0], method='brentq').root
            r0_vals[i] = r
            x0 = r
        else:
            # no root in [0,1] for this parameter; keep NaN and keep prior x0
            pass
    return r0_vals

def solve_nullcline1_curve(r0_grid, y0=0.5, maxiter=30):
    """For each r0 in grid, solve G1(r0, r1)=0 for r1 in [0,1]."""
    r1_vals = np.full_like(r0_grid, np.nan, dtype=float)

    for i, r0 in enumerate(r0_grid):
        f = lambda r1: G1(r0, r1)
        try:
            r = optimize.newton(f, x0=y0, maxiter=maxiter)
            if 0.0 <= r <= 1.0:
                r1_vals[i] = r
                y0 = r
                continue
        except Exception:
            pass
        f0, f1 = f(0.0), f(1.0)
        if np.isfinite(f0) and np.isfinite(f1) and (f0 * f1 < 0):
            r = root_scalar(f, bracket=[0.0, 1.0], method='brentq').root
            r1_vals[i] = r
            y0 = r
        else:
            pass
    return r1_vals

def plot_continuation_curves(ax, num=401):
    r1_grid = np.linspace(0.0, 1.0, num)
    r0_grid = np.linspace(0.0, 1.0, num)

    r0_of_r1 = solve_nullcline0_curve(r1_grid, x0=0.5)
    r1_of_r0 = solve_nullcline1_curve(r0_grid, y0=0.5)

    # Plot with NaNs creating breaks between branches
    ax.plot(r0_grid, r1_of_r0, label="E1 nullcline (continuation)", color='C1')
    ax.plot(r0_of_r1, r1_grid, label="E0 nullcline (continuation)", color='C0')
    ax.set_title("Nullclines (continuation curves)")
    ax.legend(loc='best')

# ----------------------------
# Run and plot both approaches
# ----------------------------
fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)

# Method A: contours
plot_contours(axs[0])

# Method B: continuation + robust fallback
plot_continuation_curves(axs[1])

for ax in axs:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("r0")
    ax.set_ylabel("r1")
    ax.grid(alpha=0.3)
    ax.axis("square")

plt.tight_layout()
plt.show()
