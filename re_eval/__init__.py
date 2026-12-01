"""RE-Eval: repeat/explore-aware evaluation for generative dynamic link prediction.

Modules
-------
data        parse SimpleDyG-style ``*.link_prediction`` files into queries
metrics     per-query metrics (NDCG@k, Jaccard, repeat/explore decomposition)
collapse    run-level degeneracy diagnostics (mode share, coverage, Gini, entropy)
heuristics  non-oracle heuristic predictors with validation-chosen set size
predictions loaders/converters for saved model predictions
stats       paired statistics (t CI, sign test, bootstrap, Holm)
report      command line entry point: ``python -m re_eval.report``
"""

__version__ = "0.1.0"
