"""Post-execution analyses for the IEEE Access revision (v0.4.0).

Every analysis reads a completed run root (``csv/``) read-only and writes to a
separate analysis directory: ``csv/`` (quantitative outputs), ``keys/``
(paper values with exact precision and format), ``tables/`` (booktabs
``tabular`` only) and ``figures/`` (vector PDF + PNG preview).
"""
