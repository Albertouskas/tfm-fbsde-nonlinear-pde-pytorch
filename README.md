# Deep FBSDE Solver with PyTorch

This repository implements deep-learning solvers for high-dimensional nonlinear parabolic partial differential equations (PDEs) using forward-backward stochastic differential equations (FBSDEs) and PyTorch.

The implementation follows the method proposed by Han, Jentzen and E for solving nonlinear PDEs with neural networks, and is developed and evaluated in the accompanying master's thesis:

- **Thesis:** [TFM_UC3M.pdf](../../Alberto/TFM_UC3M.pdf)
- **Main implementation:** [`main_TFM_FINAL.py`](main_TFM_FINAL.py)
- **Additional experiments:** [`Black_Scholes_Jentzen_Method_TFM.py`](Black_Scholes_Jentzen_Method_TFM.py)
- **Stochastic-calculus examples:** [`basic.py`](basic.py)

> The thesis PDF is not stored inside this repository. The link above uses the original local path used during development.

## Contents

1. [Overview](#overview)
2. [Mathematical formulation](#mathematical-formulation)
3. [Deep FBSDE algorithm](#deep-fbsde-algorithm)
4. [Implemented models](#implemented-models)
5. [Neural-network architecture](#neural-network-architecture)
6. [Loss functions](#loss-functions)
7. [Training configuration](#training-configuration)
8. [Running the code](#running-the-code)
9. [Numerical results](#numerical-results)
10. [Code structure and reproducibility](#code-structure-and-reproducibility)
11. [Limitations and extensions](#limitations-and-extensions)
12. [References](#references)

## Overview

Many nonlinear PDEs become intractable with deterministic grid methods as their dimension grows. The FBSDE approach avoids a space-time grid: it simulates random trajectories of a forward diffusion process and trains a neural network to enforce the backward terminal condition.

The repository studies three nonlinear problems:

- **Hamilton-Jacobi-Bellman (HJB):** stochastic optimal control.
- **Allen-Cahn (AC):** nonlinear reaction-diffusion with two stable phases.
- **Merton portfolio optimization:** risk-sensitive utility and portfolio allocation.

The main PyTorch script contains all three solvers and demonstrates MSE, Huber and log-cosh terminal losses. The loss selection is made directly in the training loop.

## Mathematical formulation

### General semilinear parabolic PDE

This work considers PDEs of the form

$$
\frac{\partial u}{\partial t}(t,x)
+
\frac{1}{2}\operatorname{Tr}\left[
\sigma\sigma^\top(t,x)\,H_x u(t,x)
\right]
+
\mu^\top(t,x)\nabla_x u(t,x)
+
f\left(t,x,u(t,x),\sigma^\top(t,x)\nabla_x u(t,x)\right)
=0,
$$

for $t\in[0,T]$ and $x\in\mathbb R^d$, with terminal condition

$$
u(T,x)=g(x).
$$

Here:

- $u:[0,T]\times\mathbb R^d\to\mathbb R$ is the unknown PDE solution.
- $H_x u$ is the Hessian of $u$.
- $\nabla_x u$ is the gradient of $u$.
- $\mu$ is a drift vector.
- $\sigma$ is a diffusion matrix.
- $f$ is the nonlinear generator or driver.
- $g$ specifies the terminal condition.

### Forward and backward processes

The nonlinear Feynman-Kac relation connects the PDE with the coupled FBSDE

$$
dX_t=\mu(t,X_t)\,dt+\sigma(t,X_t)\,dW_t,
\qquad X_0=x_0,
$$

$$
dY_t=
-f(t,X_t,Y_t,Z_t)\,dt
+
Z_t^\top dW_t,
\qquad Y_T=g(X_T).
$$

Equivalently, the backward process can be written in integral form:

$$
Y_t
=
g(X_T)
+
\int_t^T f(s,X_s,Y_s,Z_s)\,ds
-
\int_t^T Z_s^\top dW_s.
$$

Under the nonlinear Feynman-Kac theorem,

$$
Y_t=u(t,X_t),
\qquad
Z_t=\sigma^\top(t,X_t)\nabla_x u(t,X_t).
$$

Therefore, learning $(Y_t,Z_t)$ along simulated forward paths is equivalent to approximating the PDE solution and its gradient.

## Deep FBSDE algorithm

The implementation uses the following discretization and training procedure.

1. Split $[0,T]$ into $N$ intervals:

   $$
   t_n=n\Delta t,\qquad \Delta t=T/N.
   $$

2. Generate $M$ independent Brownian trajectories.
3. Set $X_0=x_0$ and initialize $Y_0$ with a neural network.
4. For each time step:
   - evaluate $Y_t=\mathcal N_\theta(t,X_t)$;
   - compute

     $$
     Z_t=\nabla_{X_t}Y_t
     =
     \nabla_{X_t}\mathcal N_\theta(t,X_t)
     $$

     using PyTorch automatic differentiation;
   - advance $X_t$ with Euler-Maruyama;
   - advance $Y_t$ using the problem-specific BSDE generator.
5. At $T$, compare the propagated $Y_T$ with $g(X_T)$.
6. Backpropagate the terminal loss and update the network parameters.
7. Repeat until the epoch limit or stopping threshold is reached.

The Euler-Maruyama update is

$$
X_{n+1}
=
X_n
+
\mu(t_n,X_n)\Delta t
+
\sigma(t_n,X_n)\Delta W_n.
$$

The backward update is

$$
Y_{n+1}
=
Y_n
+
f(t_n,X_n,Y_n,Z_n)\Delta t
+
Z_n^\top\Delta W_n.
$$

The sign and remaining terms in the BSDE must be written consistently with the sign convention of the target PDE.

## Implemented models

### 1. Hamilton-Jacobi-Bellman equation

The thesis studies

$$
\frac{\partial u}{\partial t}(t,x)
+
\Delta u(t,x)
-
\|\nabla_x u(t,x)\|^2
=0,
\qquad
u(T,x)=g(x).
$$

For $\sigma=\sqrt{2}$, the associated FBSDE is

$$
dX_t=\sqrt{2}\,dW_t,
$$

$$
dY_t=\|Z_t\|^2\,dt+\sqrt{2}Z_t^\top dW_t,
\qquad
Y_T=g(X_T).
$$

The terminal condition used in the main HJB experiment is

$$
g(x)=\log\left(\frac{1+\|x\|^2}{2}\right).
$$

For the thesis configuration,

$$
d=100,\qquad T=1,\qquad x_0=\mathbf 0,\qquad N=80,\qquad M=100.
$$

The repository implementation also exposes an initial state of all ones. Changing $x_0$ changes the associated Monte Carlo reference value and should be synchronized with any closed-form comparison.

The HJB exact reference is calculated with Monte Carlo paths:

$$
u(0,x_0)
=
-\log \mathbb E\left[
\exp\left(-g\left(x_0+\sqrt{2}W_T\right)\right)
\right].
$$

### 2. Allen-Cahn equation

The Allen-Cahn PDE is

$$
\frac{\partial u}{\partial t}
+
\frac{1}{2}\Delta u
+
u-u^3
=0.
$$

With $dX_t=dW_t$, the corresponding FBSDE generator is

$$
f(t,X_t,Y_t,Z_t)=-Y_t+Y_t^3,
$$

$$
dY_t=(-Y_t+Y_t^3)\,dt+Z_t^\top dW_t,
\qquad
Y_T=g(X_T).
$$

The terminal condition is

$$
g(x)=\frac{1}{2+0.4\|x\|^2}.
$$

In the thesis benchmark,

$$
d=20,\qquad T=0.3,\qquad x_0=\mathbf 0.
$$

The 20-dimensional reference value is $u(0,0)\approx0.30879$. This repository run also contains a 100-dimensional configuration. For that case, the known reference does not apply directly; the empirical mean of $g(X_T)$ is used as a terminal diagnostic instead.

The Allen-Cahn reaction term has two stable states, $u=\pm1$, and represents competing nonlinear phases.

### 3. Merton portfolio optimization

The Merton formulation implemented in this repository uses the utility

$$
U(x)=-e^{-\eta\|x\|},\qquad \eta>0.
$$

The related PDE contains the semilinear term

$$
f(t,x,y,z)
=
-\frac{\|\mu\|^2}{2\gamma}\|z\|^2,
$$

where $\mu$ is the risk-premium vector and $\gamma>0$ is risk aversion.

The implemented one-dimensional configuration uses

$$
d=1,\qquad T=1,\qquad \eta=0.5,\qquad
\mu=0.6,\qquad \gamma=0.4.
$$

For the one-dimensional exact utility setup, the code uses

$$
u(t,x)
=
\exp\left(-\frac{\|\mu\|^2}{2}(T-t)\right)
U(x).
$$

The backward trajectory uses

$$
Y_{n+1}
=
Y_n-f(t_n,X_n,Y_n,Z_n)\Delta t
+
Z_n^\top\Delta W_n.
$$

The code also provides a Monte Carlo terminal benchmark. It is optional and is used by setting `use_monte_carlo_Y0 = True`.

## Neural-network architecture

For HJB and Allen-Cahn, [`main_TFM_FINAL.py`](main_TFM_FINAL.py) uses a network to represent

$$
Y_t\approx \mathcal N_\theta(t,X_t).
$$

The network receives $(t,x)$, concatenates time and state, and uses three hidden layers:

```text
d + 1 -> hidden -> hidden -> hidden -> 1
```

The hidden width is

$$
h=\left\lfloor\frac{2d}{3}\right\rfloor+1.
$$

Each hidden layer uses ReLU:

$$
\operatorname{ReLU}(a)=\max(a,0).
$$

The control for $Z_t$ is obtained automatically:

$$
Z_t
=
\nabla_{X_t}\mathcal N_\theta(t,X_t).
$$

The Merton implementation uses a feed-forward network to represent $Z_t$, while $Y_0$ is stored as a PyTorch parameter.

## Loss functions

The default terminal loss in the code is MSE:

$$
\mathcal L_{\mathrm{MSE}}
=
\frac{1}{M}\sum_{m=1}^{M}
\left(Y_T^{(m)}-g(X_T^{(m)})\right)^2.
$$

Additional losses are implemented but commented out:

$$
\mathcal L_{\mathrm{Huber}}
=
\frac{1}{M}\sum_m
\begin{cases}
\frac{1}{2}e_m^2, & |e_m|\leq\delta,\\
\delta(|e_m|-\delta/2), & |e_m|>\delta,
\end{cases}
$$

where $e_m=Y_T^{(m)}-g(X_T^{(m)})$, and

$$
\mathcal L_{\mathrm{log-cosh}}
=
\frac{1}{M}\sum_m
\log\left(\cosh(e_m)\right).
$$

To switch loss, select one of the loss lines in each training loop and leave the others commented.

### Observations from the thesis

- Huber and log-cosh reduced terminal loss and often training time relative to MSE.
- Huber and MSE had competitive HJB accuracy.
- No alternative loss consistently dominated MSE for every PDE.
- The results motivate robustness and loss-shape comparison rather than assuming one loss is universally optimal.

Thesis timing and value comparisons are stochastic empirical observations. Execution timing, final values and relative errors may change with random seeds and hardware.

## Training configuration

The standard configuration in [`main_TFM_FINAL.py`](main_TFM_FINAL.py) is:

| Parameter | HJB | Allen-Cahn | Merton |
|---|---:|---:|---:|
| Horizon $T$ | 1 | 1 | 1 |
| Time steps $N$ | 80 | 80 | 80 |
| Trajectories | 100 | 100 | 200 |
| Epoch limit | 3000 | 3000 | 3000 |
| Learning rate | 0.015 | 0.015 | 0.015 |
| Hidden width | $2d/3+1$ | $2d/3+1$ | $2d/3+1$ |
| Activation | ReLU | ReLU | ReLU |
| Optimizer | Adam | AdamW | AdamW |

The HJB and Allen-Cahn solvers use `ReduceLROnPlateau`. The Merton implementation also uses a plateau scheduler.

## Running the code

### Dependencies

```text
numpy
torch
matplotlib
seaborn
```

Install them in an activated Python environment:

```bash
python -m pip install numpy torch matplotlib seaborn
```

### Main experiment

Run all problem blocks in the final script:

```bash
python main_TFM_FINAL.py
```

The script prints loss, $Y_0$, terminal values and relative errors and creates convergence and loss plots.

To run only one loss:

1. Open [`main_TFM_FINAL.py`](main_TFM_FINAL.py).
2. Uncomment the desired Huber or log-cosh loss line.
3. Comment out the active MSE line.

Keep $d$, $N$, $M$, $T$, network architecture and initialization fixed when comparing results.

## Numerical results

The thesis reports representative MSE baseline results:

| Problem | Dimension | Predicted $Y_0$ | Reference | Relative error | Training time |
|---|---:|---:|---:|---:|---:|
| HJB | 100 | 4.5879 | 4.5809 | 0.0015 | 564.53 s |
| Merton | 1 | -0.5068 | -0.5066 | 0.0004 | 131.23 s |
| Merton | 100 | -0.0042 | — | — | 297.19 s |
| Allen-Cahn | 20 | 0.3117 | 0.3088 | 0.0093 | 407.85 s |
| Allen-Cahn | 100 | 0.0980 | — | — | 520.21 s |

The thesis loss comparison is:

| Problem | Loss | Final loss | Predicted $Y_0$ | Relative error |
|---|---|---:|---:|---:|
| HJB 100D | MSE | 0.0204 | 4.5879 | 0.0015 |
| HJB 100D | Huber | 0.0067 | 4.5861 | 0.0016 |
| HJB 100D | log-cosh | 0.0070 | 4.5841 | 0.0023 |
| Allen-Cahn 20D | MSE | 0.0012 | 0.3117 | 0.0093 |
| Allen-Cahn 20D | Huber | 0.0006 | 0.3144 | 0.0182 |
| Allen-Cahn 20D | log-cosh | 0.0006 | 0.3116 | 0.0092 |

These values are empirical snapshots. They are useful for validation and comparison but should not be presented as deterministic guarantees.

## Code structure and reproducibility

| File | Purpose |
|---|---|
| [`main_TFM_FINAL.py`](main_TFM_FINAL.py) | Final thesis implementation: HJB, Allen-Cahn and Merton |
| [`Black_Scholes_Jentzen_Method_TFM.py`](Black_Scholes_Jentzen_Method_TFM.py) | Earlier Black-Scholes/Jentzen experiments |
| [`basic.py`](basic.py) | Basic stochastic-process and Euler-Maruyama examples |

For reproducible comparisons:

```python
import random
import numpy as np
import torch

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
```

Useful invariants to verify:

- Brownian increments use $\sqrt{\Delta t}$.
- $X_t$ and $Y_t$ use the same simulated path batch.
- $Z_t=\nabla_{X_t}Y_t$ is computed before advancing $X_t$.
- The terminal loss always compares $Y_T$ with $g(X_T)$.
- The HJB and Allen-Cahn simulations use matching $d$, $T$ and $N$.
- Relative-error denominators are nonzero.

## Limitations and extensions

This is an educational implementation of the deep BSDE approach, not a production PDE or finance library.

Known limitations:

- A fixed number of paths and time steps is used.
- No formal convergence or uncertainty intervals are reported.
- Terminal losses operate on Monte Carlo samples, so noisy gradients are expected.
- Random seeds are not fixed by default.
- The Merton implementation should be checked carefully when generalizing to $d>1$.
- The scripts do not provide a command-line interface.

Possible extensions:

- add deterministic seeds and experiment configuration;
- split HJB, Allen-Cahn and Merton solvers into modules;
- add unit tests for Euler-Maruyama paths, terminal conditions and loss functions;
- support GPU tensors throughout;
- use common timestep, trajectory and network abstractions;
- add confidence intervals and standard errors for Monte Carlo estimates;
- generalize the Merton implementation to arbitrary $d$;
- provide a CLI accepting PDE, dimension, loss and seed arguments.

## References

Core references used in the thesis:

1. Han, Jentzen and E., "Solving high-dimensional partial differential equations using deep learning," *PNAS*, 2018.
2. E. Pardoux and S. Tang, "Forward-backward stochastic differential equations and quasilinear parabolic PDEs."
3. H. Pham, *Continuous-Time Stochastic Control and Optimization with Financial Applications*.
4. D. J. Higham, "An algorithmic introduction to numerical simulation of stochastic differential equations."
5. H. Pham, X. Warin and M. Germain, "Neural networks-based backward scheme for fully nonlinear PDEs."

The complete bibliography and derivations are available in the thesis listed at the beginning of this document.
