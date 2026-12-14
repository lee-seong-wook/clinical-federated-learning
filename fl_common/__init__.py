"""Shared code for the clinical federated-learning experiments.

Every notebook and script in this repository builds on the same pieces:

- ``paths``      where the input tables and the checkpoints live
- ``runtime``    seeding, device selection, round counts
- ``data``       per-cohort cleaning, splits, imputation/scaling, loaders
- ``models``     the small MLP used by every task
- ``federated``  IID client splits, local training, FedAvg aggregation
- ``metrics``    binary and multiclass evaluation
- ``checkpoints`` save / load / random-sample inference
- ``plots``      training curves and SHAP summaries
"""
