# Bayesian Optimization & Gaussian Process Surrogate Lab

A from-scratch black-box optimization lab built with **Python**, **NumPy**, **SciPy**, **Matplotlib**, and **Streamlit** that models expensive multimodal objectives using **Cholesky-stabilized Gaussian Processes** (**RBF** and **Matérn 5/2** kernels), compares **Expected Improvement (EI)**, **Upper Confidence Bound (UCB)**, and **Probability of Improvement (PI)** acquisition strategies, and benchmarks simple regret against **Random Search**.

🚀 **Live Demo:** [Try the Bayesian Optimization & GP Lab Here](https://oscar-bo-gp-lab.streamlit.app/)

## Modular Bayesian Optimization Architecture
```mermaid
flowchart LR
    A["Initial Samples<br/>(x₀, y₀) from f(x) + ε"] --> B["Gaussian Process Surrogate<br/>Cholesky Factorization (RBF / Matérn 5/2)"]
    B --> C["Posterior Prediction<br/>Mean μ(x) & Uncertainty σ(x)"]
    C --> D["Acquisition Optimization<br/>EI / UCB / PI Maximization"]
    D --> E["Sequential Evaluation<br/>Simple Regret vs. Random Search"]
```

## Project Structure
* `src/gp_surrogate.py` — Implements a from-scratch **GaussianProcess1D** regressor with **RBF** and **Matérn 5/2** kernels, Cholesky factorization (`scipy.linalg.cho_factor` / `cho_solve`) for numerical stability, and posterior mean/standard deviation inference.
* `src/bo_acquisition.py` — Defines a multimodal black-box objective, implements **Expected Improvement (EI)**, **Upper Confidence Bound (UCB)**, and **Probability of Improvement (PI)** acquisition functions, executes sequential Bayesian Optimization with duplicate avoidance, and benchmarks convergence/simple regret against **Random Search**.
* `app.py` — Interactive Streamlit workstation with controls for kernel choice, acquisition function, evaluation budget, length-scale ($\ell$), and exploration weight ($\kappa$ / $\xi$), visualizing the GP posterior with 95% confidence bands, the acquisition curve, incumbent convergence, and log-scale simple regret.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Cholesky-Stabilized Surrogate:** Avoids explicit matrix inversion by factoring the jitter-regularized covariance matrix via Cholesky decomposition for accurate posterior variance estimates.
* **Explicit Exploration–Exploitation Control:** Lets users tune $\kappa$ (UCB) or $\xi$ (EI/PI) and kernel length-scale $\ell$ in real time to observe how the acquisition peak shifts between uncertain regions and promising modes.
* **Sample-Efficiency Benchmarking:** Tracks both best observed value and log-scale simple regret against a budget-matched Random Search baseline initialized on the exact same starting points.

<img width="805" height="426" alt="image" src="https://github.com/user-attachments/assets/b4044854-d2cc-4013-b318-ea9f88b61429" />
