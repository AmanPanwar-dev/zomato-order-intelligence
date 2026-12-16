## What I noticed (neural network)

**1: Which model should be served, and why?**

I recommend serving XGBoost. On the test set it had a higher PR-AUC (0.3205 against 0.2888), caught more cancellations (recall 0.6051 against 0.5032) and cost less (INR 5,330 against INR 5,669 per 1,000 orders). The network's precision was only slightly better (0.2201 against 0.2116). On interpretability, XGBoost can be explained with SHAP, and the network would need extra work to explain. On operating cost, XGBoost is tiny and quick, while the network needs PyTorch, a large library that makes the service heavier. The network's training loss kept falling while its validation score stopped improving, so it started to memorise. The network does not earn a place in production here.