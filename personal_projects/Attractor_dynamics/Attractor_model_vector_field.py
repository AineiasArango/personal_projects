import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize

#Nice bistability for sigmoid
w_00 = w_11 = 1.6
w_01 = w_10 = 1.4
w_02 = w_12 = -1.3
w_20 = w_21 = 1.2
w_22 = 0.0
beta = 7.0
theta = 0.5
I_0 = 0.50
I_1 = 0.50
I_2 = 0.20


def sigmoid(x): return 1/(1+np.exp(-beta*(x-theta)))

def ReLU(x):
    more_array = np.greater_equal(x,theta*np.ones_like(x))
    return more_array*x

def GeLU(x):
    return 0.5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+0.044715*np.power(x,3))))

# Fast inhibition: r2 as instantaneous function of (r0,r1)
def r2_fast(r0, r1):
    return sigmoid(w_20*r0 + w_21*r1 + I_2)

# 2D dynamics (fast-I reduced Wilson–Cowan)
def dr0_dt(r0, r1):
    r2 = r2_fast(r0, r1)
    inp0 = w_00*r0 + w_01*r1 + w_02*r2 + I_0
    return -r0 + sigmoid(inp0)

def dr1_dt(r0, r1):
    r2 = r2_fast(r0, r1)
    inp1 = w_10*r0 + w_11*r1 + w_12*r2 + I_1
    return -r1 + sigmoid(inp1)

# Nullcline functions (zero where nullclines lie)
def G0(r0, r1): return dr0_dt(r0, r1)  # E0 nullcline: G0=0
def G1(r0, r1): return dr1_dt(r0, r1)  # E1 nullcline: G1=0

# ---- Grid for plotting ----
n = 41  # density of vector field (keep modest so arrows readable)
x = np.linspace(0, 1, n)
y = np.linspace(0, 1, n)
R0, R1 = np.meshgrid(x, y, indexing='xy')

U = dr0_dt(R0, R1)
V = dr1_dt(R0, R1)

# Normalize arrows so they’re not huge in fast regions
speed = np.hypot(U, V)
eps = 1e-9
U_n = U / (speed + eps)
V_n = V / (speed + eps)

# ---- Fine grid for smooth contours / streamlines ----
xf = np.linspace(0, 1, 401)
yf = np.linspace(0, 1, 401)
R0f, R1f = np.meshgrid(xf, yf, indexing='xy')
G0f = G0(R0f, R1f)
G1f = G1(R0f, R1f)

# ---- Find fixed points (intersections of nullclines) ----
# Start from coarse candidates where both |Gi| are small, then refine with fsolve
cands = []
mask = (np.abs(G0f) < 2e-3) & (np.abs(G1f) < 2e-3)
ys, xs = np.where(mask)
for i, j in zip(ys, xs):
    cands.append((R0f[i, j], R1f[i, j]))

# Deduplicate nearby candidates
uniq = []
for p in cands:
    if all(np.hypot(p[0]-q[0], p[1]-q[1]) > 0.02 for q in uniq):
        uniq.append(p)

fixed = []
for r0g, r1g in uniq:
    try:
        sol = optimize.fsolve(lambda z: [G0(z[0], z[1]), G1(z[0], z[1])],
                              x0=[r0g, r1g], xtol=1e-10, maxfev=200)
        r0s, r1s = float(np.clip(sol[0], 0, 1)), float(np.clip(sol[1], 0, 1))
        # keep unique refined points
        if all(np.hypot(r0s-q[0], r1s-q[1]) > 1e-3 for q in fixed):
            fixed.append((r0s, r1s))
    except Exception:
        pass

# ---- Classify stability via Jacobian eigenvalues ----
def jacobian(r0, r1, h=1e-5):
    # finite-difference partials
    f = dr0_dt; g = dr1_dt
    dfx = (f(r0+h, r1) - f(r0-h, r1)) / (2*h)
    dfy = (f(r0, r1+h) - f(r0, r1-h)) / (2*h)
    dgx = (g(r0+h, r1) - g(r0-h, r1)) / (2*h)
    dgy = (g(r0, r1+h) - g(r0, r1-h)) / (2*h)
    return np.array([[dfx, dfy],
                     [dgx, dgy]])

def classify(fp):
    J = jacobian(fp[0], fp[1])
    eig = np.linalg.eigvals(J)
    if np.all(np.real(eig) < 0):
        return 'stable'
    elif np.any(np.real(eig) > 0) and np.any(np.real(eig) < 0):
        return 'saddle'
    else:
        return 'unstable'

# ---- Plot ----
plt.figure(figsize=(7,7))

# Streamlines colored by speed (nice overview)
plt.streamplot(R0, R1, U, V, density=1.2, linewidth=1, arrowsize=1.0, minlength=0.1)

# Or instead of streamplot, a quiver (uncomment if you prefer):
#plt.quiver(R0, R1, U_n, V_n, angles='xy', scale_units='xy', scale=20, width=0.0025, alpha=0.8)

# Nullclines
c1 = plt.contour(R0f, R1f, G0f, levels=[0.0], colors='C0', linewidths=2)  # E0 nullcline
c2 = plt.contour(R0f, R1f, G1f, levels=[0.0], colors='C1', linestyles='--', linewidths=2)  # E1 nullcline

# Fixed points
for r0s, r1s in fixed:
    kind = classify((r0s, r1s))
    if kind == 'stable':
        plt.plot(r0s, r1s, 'ko', ms=7, label='stable FP' if 'stable FP' not in plt.gca().get_legend_handles_labels()[1] else "")
    elif kind == 'saddle':
        plt.plot(r0s, r1s, 'ks', ms=7, mfc='white', label='saddle FP' if 'saddle FP' not in plt.gca().get_legend_handles_labels()[1] else "")
    else:
        plt.plot(r0s, r1s, 'k^', ms=7, mfc='white', label='unstable FP' if 'unstable FP' not in plt.gca().get_legend_handles_labels()[1] else "")

plt.xlim(0,1); plt.ylim(0,1)
plt.xlabel('r0'); plt.ylabel('r1')
plt.title('Phase portrait with nullclines and fixed points')
plt.grid(alpha=0.3)
plt.axis('square')
plt.legend(loc='best')
plt.tight_layout()
plt.show()
