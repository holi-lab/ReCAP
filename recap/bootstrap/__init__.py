"""Preference-pair construction for DPO training.

- ``profile_preferences``: build (chosen, rejected) profile pairs per post by
  sampling 16 candidates, scoring with the predictor's F1, and pairing the
  top-K with the bottom-K above a minimum utility margin (Appendix C.1:
  K=4, δ=0.05).

- ``query_preferences``: build (chosen, rejected) query pairs per post using
  global NDCG@5 quantiles from the record-level utility scores. Paper Appendix
  D.4 uses per-predictor thresholds (Table 10) and a margin of 0.10.
"""
