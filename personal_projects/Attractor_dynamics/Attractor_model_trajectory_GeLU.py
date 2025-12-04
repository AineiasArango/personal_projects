# -*- coding: utf-8 -*-
"""
Created on Fri Oct 24 11:43:17 2025

@author: sakai
"""

import numpy as np
import matplotlib.pyplot as plt

# --- Parameters (bistable) ---
#Nice bistability
w_00 = w_11 = 1.0
w_01 = 5
w_10 = 2
w_02 = w_12 = -0.4
w_20 = w_21 = 1.5
w_22 = 0.0
beta = 7.0
theta = 0.5
I_0 = 0.0
I_1 = 0.0
I_2 = 0.0


tau_E = 0.02  # s

def sig(x): return 1/(1+np.exp(-beta*(x-theta)))

def ReLU(x):
    more_array = np.greater_equal(x,theta*np.ones_like(x))
    return more_array*x

def GeLU(x):
    return 0.5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+0.044715*np.power(x,3))))

def r2_fast(r0, r1): return GeLU(w_20*r0 + w_21*r1 + I_2)

def drdt(r0, r1, I0, I1):
    r2 = r2_fast(r0, r1)
    x0 = w_00*r0 + w_01*r1 + w_02*r2 + I0
    x1 = w_10*r0 + w_11*r1 + w_12*r2 + I1
    dr0 = (-r0 + GeLU(x0)) / tau_E
    dr1 = (-r1 + GeLU(x1)) / tau_E
    return dr0, dr1

def simulate(trial='E0', A=0.15, T=0.10, Ttot=1.2, dt=5e-4):
    steps = int(Ttot/dt)
    r0 = np.zeros(steps); r1 = np.zeros(steps)
    # start near the middle (or any baseline)
    r0[0], r1[0] = 0.0, 0.0
    for k in range(steps-1):
        t = k*dt
        I0 = I_0 + (A if (trial=='E0' and t < T) else 0.0)
        I1 = I_1 + (A if (trial=='E1' and t < T) else 0.0)
        dr0, dr1 = drdt(r0[k], r1[k], I0, I1)
        # Euler step (dt small; RK4 optional)
        r0[k+1] = np.clip(r0[k] + dt*dr0, 0, 1)
        r1[k+1] = np.clip(r1[k] + dt*dr1, 0, 1)
    return r0, r1, np.linspace(0, Ttot, steps)

def simulate_delta(trial='E0', A=0.15, T=0.10, Ttot=1.2, dt=5e-4):
    steps = int(Ttot/dt)
    r0 = np.zeros(steps); r1 = np.zeros(steps)
    # start near the middle (or any baseline)
    r0[0], r1[0] = 0.0, 0.8
    pulsed = False
    for k in range(steps-1):
        t = k*dt
        I0 = I_0
        I1 = I_1
        if (trial=='E0' and t > T and pulsed==False):
            I0 = I_0 + A
            pulsed = True
        elif (trial=='E1' and t > T and pulsed==False):
            I1 = I_1 + A
            pulsed = True
        else:
            pass
        dr0, dr1 = drdt(r0[k], r1[k], I0, I1)
        # Euler step (dt small; RK4 optional)
        r0[k+1] = np.clip(r0[k] + dt*dr0, 0, 1)
        r1[k+1] = np.clip(r1[k] + dt*dr1, 0, 1)
    return r0, r1, np.linspace(0, Ttot, steps)

# --- Run two trials (pulse to E0, then to E1) ---
r0_A, r1_A, t = simulate_delta('E0', A=0.15, T=0.15)
r0_B, r1_B, _ = simulate_delta('E1', A=0.15, T=0.15)

# --- Plot time courses ---
plt.figure(figsize=(9,4))
plt.subplot(1,2,1)
plt.plot(t, r0_A, label='r0 (trial A: pulse to E0)')
plt.plot(t, r1_A, label='r1 (trial A)')
plt.axvspan(0, 0.15, color='k', alpha=0.1, label='pulse')
plt.xlabel('time (s)'); plt.ylabel('rate'); plt.ylim(0,1); plt.legend(); plt.grid(alpha=0.3)
plt.title('Trial A → settle at E0-high / E1-low')

plt.subplot(1,2,2)
plt.plot(t, r0_B, label='r0 (trial B: pulse to E1)')
plt.plot(t, r1_B, label='r1 (trial B)')
plt.axvspan(0, 0.15, color='k', alpha=0.1, label='pulse')
plt.xlabel('time (s)'); plt.ylabel('rate'); plt.ylim(0,1); plt.legend(); plt.grid(alpha=0.3)
plt.title('Trial B → settle at E1-high / E0-low')
plt.tight_layout(); plt.show()

# --- Optional: phase portrait with streamlines + nullclines ---
grid = np.linspace(0,1,41)
R0, R1 = np.meshgrid(grid, grid, indexing='xy')
U, V = drdt(R0, R1, I_0, I_1)

xf = np.linspace(0,1,401)
yf = np.linspace(0,1,401)
R0f, R1f = np.meshgrid(xf, yf, indexing='xy')
# nullclines
def G0(r0,r1):
    r2=r2_fast(r0,r1); x0=w_00*r0+w_01*r1+w_02*r2+I_0; return -r0+sig(x0)
def G1(r0,r1):
    r2=r2_fast(r0,r1); x1=w_10*r0+w_11*r1+w_12*r2+I_1; return -r1+sig(x1)
G0f, G1f = G0(R0f, R1f), G1(R0f, R1f)
speed = np.hypot(U,V)

plt.figure(figsize=(6,6))
plt.imshow(speed, origin='lower', extent=[0,1,0,1], cmap='plasma', alpha=0.35, interpolation='bilinear')
plt.streamplot(R0, R1, U, V, color='k', density=1.2, linewidth=1)
plt.contour(R0f, R1f, G0f, levels=[0], colors='C0', linewidths=2, linestyles='--',)
plt.contour(R0f, R1f, G1f, levels=[0], colors='C1', linewidths=2, linestyles='--')
# overlay the two trial trajectories
plt.plot(r0_A, r1_A, 'C0', lw=2); plt.plot(r0_B, r1_B, 'C1', lw=2)
plt.xlim(0,1); plt.ylim(0,1); plt.axis('square')
plt.xlabel('r0'); plt.ylabel('r1'); plt.title('Phase portrait + nullclines + trial trajectories')
plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
