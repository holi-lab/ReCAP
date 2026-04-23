#!/usr/bin/env python
"""Build Query-Generator DPO preference pairs (Appendix D.4: margin 0.10).

Per-predictor thresholds (Table 10):
    Llama-3.1-8B-Instruct   --pos-threshold 0.65  --neg-threshold 0.55
    Llama-3.3-70B-Instruct  --pos-threshold 0.75  --neg-threshold 0.65
    GPT-4o-mini             --pos-threshold 0.55  --neg-threshold 0.45
"""
from recap.bootstrap.query_preferences import main

if __name__ == "__main__":
    main()
