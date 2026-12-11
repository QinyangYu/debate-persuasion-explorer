# HW4 results

Seeds: 7400, 7401, 7402, 7403, 7404. Mean ± SD over seeds. Δ = same-seed difference in validation Switch PR-AUC (seeds better).

| Variant | Parameters (trainable) | Validation PR-AUC | Test PR-AUC | Test balanced acc. | Test Switch F1 | Δ vs HW2 | Δ vs HW3 | Train loss @60 | Validation loss @60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HW2 MLP (baseline) | 24,450 (24,450) | 0.299 ± 0.004 | 0.386 ± 0.018 | 0.681 ± 0.013 | 0.332 ± 0.012 |  | -0.0025 ± 0.0012 (0/5) | 0.336 ± 0.002 | 0.586 ± 0.013 |
| HW3 global issue attention ★ | 24,498 (24,498) | 0.301 ± 0.005 | 0.387 ± 0.019 | 0.685 ± 0.013 | 0.332 ± 0.014 | +0.0025 ± 0.0012 (5/5) |  | 0.335 ± 0.002 | 0.583 ± 0.013 |
| HW4 Siamese belief encoder | 26,930 (26,930) | 0.285 ± 0.004 | 0.385 ± 0.018 | 0.694 ± 0.009 | 0.359 ± 0.016 | -0.0133 ± 0.0040 (0/5) | -0.0158 ± 0.0050 (0/5) | 0.280 ± 0.003 | 0.733 ± 0.034 |
| HW4 Siamese belief encoder + pretraining | 26,930 (26,930) | 0.280 ± 0.003 | 0.373 ± 0.018 | 0.673 ± 0.019 | 0.323 ± 0.023 | -0.0181 ± 0.0027 (0/5) | -0.0206 ± 0.0028 (0/5) | 0.273 ± 0.006 | 0.750 ± 0.017 |
| HW4 Siamese belief encoder (pretrained, frozen) | 26,930 (24,834) | 0.294 ± 0.005 | 0.374 ± 0.015 | 0.679 ± 0.010 | 0.325 ± 0.009 | -0.0042 ± 0.0053 (1/5) | -0.0068 ± 0.0052 (1/5) | 0.329 ± 0.007 | 0.589 ± 0.003 |

★ primary model in the app. The primary model has the highest mean validation Switch PR-AUC over five seeds; each exported model is its variant's seed with the highest validation PR-AUC.

## Pretraining check

Hidden stances of people unseen in pretraining (validation split): encoder 0.772 vs. per-issue majority 0.657 (3,525 hidden stances, seed 7400).

## Validation PR-AUC by voter issue coverage

| Variant | 0 issues | 1–24 issues | 25–48 issues |
|---|---:|---:|---:|
| Pairs (switchers) | 2,571 (199) | 2,701 (218) | 4,224 (195) |
| HW2 MLP (baseline) | 0.215 ± 0.010 | 0.390 ± 0.004 | 0.272 ± 0.005 |
| HW3 global issue attention | 0.216 ± 0.009 | 0.391 ± 0.004 | 0.279 ± 0.007 |
| HW4 Siamese belief encoder | 0.213 ± 0.006 | 0.365 ± 0.006 | 0.268 ± 0.008 |
| HW4 Siamese belief encoder + pretraining | 0.217 ± 0.006 | 0.351 ± 0.019 | 0.271 ± 0.013 |
| HW4 Siamese belief encoder (pretrained, frozen) | 0.212 ± 0.008 | 0.385 ± 0.010 | 0.269 ± 0.007 |

## Failure analysis: voter propensity (test set, app models)

Share of switch-probability variance between voters, over the 174 voters with at least 3 test pairs (753 pairs); observed switching: 0.39. Within-voter ROC-AUC compares a voter's own switches with the same voter's stays (88 voters with both outcomes, 313 switch-stay comparisons).

| Model | Between-voter share | Overall ROC-AUC | Within-voter ROC-AUC |
|---|---:|---:|---:|
| HW2 MLP (baseline) | 0.62 | 0.760 | 0.738 |
| HW3 global issue attention | 0.64 | 0.764 | 0.741 |
| HW4 Siamese belief encoder (pretrained, frozen) | 0.65 | 0.775 | 0.719 |

The most confident false alarm's voter, `pcmbrown`, has 10 test pairs: the primary model predicts Switch in 10 (probability 0.865–0.997), and the voter switched in 6.

## Test examples (fixed selection rule; see examples.md)

