# KAN-Torch: Kolmogorov-Arnold Networks from Scratch

> A PyTorch implementation of Kolmogorov-Arnold Networks (KAN) focused on readability, modularity, and scientific benchmarking against MLPs.

## 🔬 Abstract

This repository provides a clean, "from-scratch" implementation of the **Kolmogorov-Arnold Network (KAN)** as proposed by Liu et al. (2024). Unlike traditional Multi-Layer Perceptrons (MLPs) that rely on fixed activation functions (ReLU, GeLU) at nodes, KANs place **learnable activation functions (B-Splines)** on the edges.

The goal of this project is not just to implement the architecture, but to conduct a **fair, controlled experiment** demonstrating KAN's superior parameter efficiency and interpretability on non-linear classification tasks.

## 🚀 Key Features

* **No Black Boxes:** B-Spline basis functions are implemented from scratch using the Cox-de Boor recursion formula in pure PyTorch.
* **Research-Grade Benchmarking:** Includes a rigorous comparison suite that controls for parameter count (KAN vs. MLP).
* **Interpretability Tools:** Built-in visualization modules to inspect the learned spline shapes of individual neurons.
* **Stability Enhancements:** Implements the "SiLU residual connection" technique recommended in the original paper to stabilize training.

---

## 📊 Experimental Results

We evaluated the KAN architecture on the **Two Moons** non-linear classification dataset. To ensure a fair comparison, we constrained the baseline MLP to have a similar number of parameters.

| Model | Architecture | Parameters | Final Loss (Epoch 1000) |
| :--- | :--- | :--- | :--- |
| **KAN** | [2, 8, 2] (Grid=5, Order=3) | **288** | **0.0002** |
| **MLP** | [2, 64, 2] (ReLU) | 322 | 0.0010 |

### 1. Convergence Speed
The KAN demonstrated significantly faster optimization dynamics. By **Epoch 100**, the KAN had already achieved a loss (0.005) that the MLP struggled to reach even after 200 epochs.

![Insert your Loss Curve Image Here](plots/loss_curve.png)
*Figure 1: Training convergence on Log Scale. Note the KAN (Blue) descending orders of magnitude faster than the MLP (Orange).*

### 2. Decision Boundaries
While the MLP approximates the decision boundary using piecewise linear cuts (characteristic of ReLU networks), the KAN learns a smooth, organic curvature that fits the underlying data distribution more naturally.

![Insert your Decision Boundary Image Here](plots/decision_boundary.png)
*Figure 2: Learned decision boundaries. KAN (Left) vs MLP (Right).*

### 3. Interpretability (The "Glass Box" Nature)
One of the primary claims of the KAN paper is interpretability. Because edges are functions, we can plot them. The visualization below shows the actual functions learned by the first layer of the network.

![Insert your Interpretability Image Here](plots/spline_shapes.png)
*Figure 3: Learned activation functions for Input Feature 0. Neuron 0 (far left) clearly learned a periodic function to separate the interleaving moon shapes.*

---

## 🛠️ Implementation Details

### The Mathematical Engine
The core of this implementation is the `KANLayer`, which replaces the matrix multiplication $W \cdot x$ with a sum of non-linear functions $\phi(x)$.

$$\text{KAN Output} = \sum_{j=1}^{n} \phi_{i,j}(x_j)$$

Where $\phi$ is parameterized as a linear combination of B-Splines:

$$\phi(x) = w_b \cdot \text{SiLU}(x) + \sum_{k} c_k \cdot B_k(x)$$

This allows the network to "learn the math" required to solve the problem, rather than just learning weights.

### Directory Structure
* `Kolmogorov-Arnold Network.ipynb`: The main notebook containing the B-Spline implementation (`KANLayer`), training loops, and visualization experiments.
* `plots/`: Directory containing generated result images.

---

## 💻 Usage

### Requirements
* PyTorch
* Matplotlib
* NumPy
* Scikit-Learn (for data generation)

### Running the Experiment
1.  Clone the repository.
2.  Open `train.ipynb`.
3.  Run all cells to regenerate the dataset, train both models, and produce the comparison plots.

```python
# Minimal Example
from kan_model import KAN
model = KAN(layers_hidden=[2, 8, 2], grid_size=5)
output = model(torch.randn(10, 2))
```

📚 References
* Original Paper: Liu, Z., et al. (2024). "KAN: Kolmogorov-Arnold Networks". arXiv:2404.19756
* Documentation: PyTorch Official Docs for torch.einsum and torch.autograd.