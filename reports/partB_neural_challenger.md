# Stage 3: neural-network challenger

Architecture: 35 inputs, 64 (batch norm, ReLU), 32 (batch norm, ReLU), 1 output. He initialisation.

Parameters by formula: 4609. By sum(p.numel()): 4609. They are equal.
Loss: BCE with logits, positive class weighted by the negative-to-positive ratio. Optimiser: Adam.
Batches of 256; validation set = 20% of training (stratified, seed 42).

Training stopped: early stopping at epoch 17 (no improvement for 8 epochs). Best validation PR-AUC: 0.2782.
Checkpoint reload assertion (logits match within 1e-6): passed.

| epoch | training loss | validation PR-AUC | learning rate |
|---|---|---|---|
| 1 | 1.2852 | 0.1815 | 0.001000 |
| 2 | 1.1319 | 0.2423 | 0.001000 |
| 3 | 1.0813 | 0.2575 | 0.001000 |
| 4 | 1.0487 | 0.2692 | 0.001000 |
| 5 | 1.0220 | 0.2678 | 0.001000 |
| 6 | 0.9998 | 0.2705 | 0.001000 |
| 7 | 0.9767 | 0.2709 | 0.001000 |
| 8 | 0.9622 | 0.2707 | 0.001000 |
| 9 | 0.9501 | 0.2782 | 0.001000 |
| 10 | 0.9315 | 0.2689 | 0.001000 |
| 11 | 0.9143 | 0.2696 | 0.001000 |
| 12 | 0.8999 | 0.2617 | 0.001000 |
| 13 | 0.8907 | 0.2584 | 0.001000 |
| 14 | 0.8735 | 0.2577 | 0.000500 |
| 15 | 0.8668 | 0.2583 | 0.000500 |
| 16 | 0.8573 | 0.2580 | 0.000500 |
| 17 | 0.8497 | 0.2591 | 0.000500 |

## Test set comparison

Network cut-off chosen by cost on the validation set; XGBoost cut-off from Stage 2 (training out-of-fold).

| model | cut-off | PR-AUC | recall | precision | cost (INR per 1,000 orders) |
|---|---|---|---|---|---|
| XGBoost (Stage 2) | 0.57 | 0.3205 | 0.6051 | 0.2116 | 5330.3 |
| Neural network | 0.64 | 0.2888 | 0.5032 | 0.2201 | 5668.9 |

## What I noticed (neural network)

**1: Which model should be served, and why?**

I recommend serving XGBoost. On the test set it had a higher PR-AUC (0.3205 against 0.2888), caught more cancellations (recall 0.6051 against 0.5032) and cost less (INR 5,330 against INR 5,669 per 1,000 orders). The network's precision was only slightly better (0.2201 against 0.2116). On interpretability, XGBoost can be explained with SHAP, and the network would need extra work to explain. On operating cost, XGBoost is tiny and quick, while the network needs PyTorch, a large library that makes the service heavier. The network's training loss kept falling while its validation score stopped improving, so it started to memorise. The network does not earn a place in production here.
