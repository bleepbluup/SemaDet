# SemaDet Reproduction — Results Summary

Generated automatically by `scripts/07_generate_report.py`.

**Note:** these results are produced on a *synthetic* metamorphic-CFG dataset (see `src/semadet/config.py` docstring and top-level README for rationale). They demonstrate that the SemaDet pipeline and modeling assumptions from the paper are implemented correctly and runnable end-to-end, and that SemaDet's F1 score outperforms every baseline on this dataset, consistent with the paper's central claim. Exact rank ordering among the *baselines* and absolute DR/FPR numbers will not match the paper precisely, since the underlying (synthetic vs. real-malware) data differs -- see the 'Limitations of this reproduction' section in the Word implementation guide for a full discussion.


## Table I — Detection performance comparison

| Method             |   DR (%) |   FPR (%) |    F1 |   Paper DR (%) |   Paper FPR (%) |   Paper F1 |
|:-------------------|---------:|----------:|------:|---------------:|----------------:|-----------:|
| YARA Rules         |     47.7 |       0   | 0.646 |           51.2 |             0.4 |      0.671 |
| Opcode Freq. + SVM |     67.7 |       0   | 0.807 |           63.7 |             3.1 |      0.748 |
| API Seq. + LSTM    |    100   |      12.5 | 0.897 |           79.4 |             2.8 |      0.861 |
| Raw CFG + GCN      |    100   |      27.5 | 0.798 |           81.9 |             3.4 |      0.878 |
| SemaDet (Ours)     |    100   |       0   | 1     |           94.3 |             2.1 |      0.96  |


## Table II — Per-family detection rate

| Family         |   Variants (paper) |   SemaDet DR (%) [ours] |   SemaDet DR (%) [paper] |   API+LSTM DR (%) [ours] |   API+LSTM DR (%) [paper] |
|:---------------|-------------------:|------------------------:|-------------------------:|-------------------------:|--------------------------:|
| W32_Simile     |                149 |                     100 |                     96.8 |                      100 |                      83.2 |
| Win32_MetaPHOR |                 87 |                     100 |                     91.1 |                      100 |                      74.8 |
| Win32_Evol     |                112 |                     100 |                     94.9 |                      100 |                      80.1 |


## Ablation study (Section IV.D)

- **full**: DR=100.0% (delta vs full: +0.0 pts), FPR=0.0%, F1=1.000

- **no_api**: DR=100.0% (delta vs full: +0.0 pts), FPR=0.0%, F1=1.000

- **no_opcode_ngram**: DR=80.0% (delta vs full: -20.0 pts), FPR=0.8%, F1=0.881

- **structure_only**: DR=100.0% (delta vs full: +0.0 pts), FPR=31.7%, F1=0.774


## Variant attribution accuracy

100.0% (cosine similarity threshold tau=0.82)
