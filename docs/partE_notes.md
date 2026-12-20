## Retraining rule

If the PSI of any model input stays above 0.2 for a full week, or the errors on recent orders rise clearly above what we saw at release, we retrain the models on fresh data. Before the new models go live, we run all the release gates again, and only deploy them if every gate passes.