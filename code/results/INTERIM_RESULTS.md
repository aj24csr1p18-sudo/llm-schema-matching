# Interim results (auto-generated from results/*.csv)

All numbers below come from executed code. Simulated-oracle rows are simulations, NOT LLM results.

## Valentine-MS, pool=all: link F1 (mean ± std over k∈{3,5,10} × 5 seeds; τ tuned on TPC-DI)

|                           |   ('mean', 'network') |   ('mean', 'pairwise') |   ('std', 'network') |   ('std', 'pairwise') |
|:--------------------------|----------------------:|-----------------------:|---------------------:|----------------------:|
| ('name', 'ChEMBL')        |                 0.526 |                  0.526 |                0.185 |                 0.185 |
| ('name', 'OpenData')      |                 0.563 |                  0.558 |                0.175 |                 0.169 |
| ('name', 'TPC-DI')        |                 0.62  |                  0.616 |                0.154 |                 0.159 |
| ('ours_evid', 'ChEMBL')   |                 0.982 |                  0.963 |                0.02  |                 0.018 |
| ('ours_evid', 'OpenData') |                 0.892 |                  0.879 |                0.046 |                 0.048 |
| ('ours_evid', 'TPC-DI')   |                 0.935 |                  0.951 |                0.025 |                 0.017 |
| ('serial', 'ChEMBL')      |                 0.93  |                  0.917 |                0.052 |                 0.055 |
| ('serial', 'OpenData')    |                 0.875 |                  0.86  |                0.047 |                 0.056 |
| ('serial', 'TPC-DI')      |                 0.86  |                  0.875 |                0.058 |                 0.048 |

Paired Wilcoxon (network − pairwise, 15 networks per cell):

| method    | domain   |   delta_f1 |   wilcoxon_p |
|:----------|:---------|-----------:|-------------:|
| name      | ChEMBL   |     0.0001 |   0.878482   |
| name      | OpenData |     0.0052 |   0.444587   |
| name      | TPC-DI   |     0.0033 |   0.646462   |
| ours_evid | ChEMBL   |     0.0199 |   0.00918142 |
| ours_evid | OpenData |     0.0132 |   0.0218243  |
| ours_evid | TPC-DI   |    -0.0164 |   0.00687404 |
| serial    | ChEMBL   |     0.013  |   0.0468533  |
| serial    | OpenData |     0.0157 |   0.0498602  |
| serial    | TPC-DI   |    -0.0149 |   0.0506124  |

## Valentine-MS, pool=noisy: link F1 (mean ± std over k∈{3,5,10} × 5 seeds; τ tuned on TPC-DI)

|                           |   ('mean', 'network') |   ('mean', 'pairwise') |   ('std', 'network') |   ('std', 'pairwise') |
|:--------------------------|----------------------:|-----------------------:|---------------------:|----------------------:|
| ('ours_evid', 'ChEMBL')   |                 0.994 |                  0.981 |                0.017 |                 0.009 |
| ('ours_evid', 'OpenData') |                 0.909 |                  0.901 |                0.037 |                 0.037 |
| ('ours_evid', 'TPC-DI')   |                 0.952 |                  0.957 |                0.023 |                 0.02  |
| ('serial', 'ChEMBL')      |                 0.933 |                  0.929 |                0.034 |                 0.032 |
| ('serial', 'OpenData')    |                 0.884 |                  0.886 |                0.05  |                 0.048 |
| ('serial', 'TPC-DI')      |                 0.902 |                  0.909 |                0.037 |                 0.035 |

Paired Wilcoxon (network − pairwise, 15 networks per cell):

| method    | domain   |   delta_f1 |   wilcoxon_p |
|:----------|:---------|-----------:|-------------:|
| ours_evid | ChEMBL   |     0.0126 |   0.0277078  |
| ours_evid | OpenData |     0.0078 |   0.114128   |
| ours_evid | TPC-DI   |    -0.005  |   0.0747355  |
| serial    | ChEMBL   |     0.0037 |   0.00960515 |
| serial    | OpenData |    -0.0029 |   0.248864   |
| serial    | TPC-DI   |    -0.0072 |   0.139414   |

## GDC (167 labelled source columns → 736 GDC attributes)

|                           |    rr |   hit1 |   hit3 |   hit5 |
|:--------------------------|------:|-------:|-------:|-------:|
| ('name', 'network')       | 0.572 |  0.485 |  0.665 |  0.665 |
| ('name', 'pairwise')      | 0.57  |  0.473 |  0.665 |  0.683 |
| ('ours_evid', 'network')  | 0.638 |  0.527 |  0.701 |  0.754 |
| ('ours_evid', 'pairwise') | 0.638 |  0.509 |  0.737 |  0.796 |
| ('serial', 'network')     | 0.607 |  0.515 |  0.659 |  0.713 |
| ('serial', 'pairwise')    | 0.614 |  0.521 |  0.677 |  0.731 |

## SIMULATED oracle, error rate 0.0: link F1 vs number of verifier calls (k∈{5,10}, 5 seeds)

|                                           |     0 |    20 |    50 |   100 |   200 |
|:------------------------------------------|------:|------:|------:|------:|------:|
| ('ChEMBL', 'hard/network')                | 0.981 | 0.995 | 0.995 | 0.996 | 0.996 |
| ('ChEMBL', 'soft/margin')                 | 0.981 | 0.984 | 0.986 | 0.996 | 1     |
| ('ChEMBL', 'soft/network')                | 0.981 | 0.995 | 0.995 | 0.996 | 0.996 |
| ('ChEMBL', 'soft/network/no-propagation') | 0.977 | 0.977 | 0.977 | 0.977 | 0.977 |
| ('ChEMBL', 'soft/network/no-selfcorrect') | 0.981 | 0.991 | 0.995 | 0.996 | 0.996 |
| ('ChEMBL', 'soft/network/sticky')         | 0.981 | 0.995 | 0.995 | 0.996 | 0.996 |
| ('ChEMBL', 'soft/random')                 | 0.981 | 0.986 | 0.986 | 0.991 | 0.991 |
| ('ChEMBL', 'soft/topscore')               | 0.981 | 0.981 | 0.981 | 0.981 | 0.981 |
| ('TPC-DI', 'hard/network')                | 0.934 | 0.959 | 0.97  | 0.976 | 0.976 |
| ('TPC-DI', 'soft/margin')                 | 0.934 | 0.934 | 0.934 | 0.934 | 0.934 |
| ('TPC-DI', 'soft/network')                | 0.934 | 0.953 | 0.969 | 0.975 | 0.989 |
| ('TPC-DI', 'soft/network/no-propagation') | 0.951 | 0.951 | 0.951 | 0.951 | 0.951 |
| ('TPC-DI', 'soft/network/no-selfcorrect') | 0.934 | 0.959 | 0.966 | 0.966 | 0.977 |
| ('TPC-DI', 'soft/network/sticky')         | 0.934 | 0.953 | 0.969 | 0.975 | 0.989 |
| ('TPC-DI', 'soft/random')                 | 0.934 | 0.94  | 0.949 | 0.952 | 0.982 |
| ('TPC-DI', 'soft/topscore')               | 0.934 | 0.934 | 0.934 | 0.934 | 0.952 |

## SIMULATED oracle, error rate 0.1: link F1 vs number of verifier calls (k∈{5,10}, 5 seeds)

|                                           |     0 |    20 |    50 |   100 |   200 |
|:------------------------------------------|------:|------:|------:|------:|------:|
| ('ChEMBL', 'hard/network')                | 0.981 | 0.972 | 0.941 | 0.916 | 0.834 |
| ('ChEMBL', 'soft/margin')                 | 0.981 | 0.984 | 0.986 | 0.992 | 0.996 |
| ('ChEMBL', 'soft/network')                | 0.981 | 0.992 | 0.995 | 0.996 | 0.995 |
| ('ChEMBL', 'soft/network/no-propagation') | 0.977 | 0.977 | 0.977 | 0.977 | 0.977 |
| ('ChEMBL', 'soft/network/no-selfcorrect') | 0.981 | 0.991 | 0.993 | 0.995 | 0.996 |
| ('ChEMBL', 'soft/network/sticky')         | 0.981 | 0.994 | 0.989 | 0.989 | 0.989 |
| ('ChEMBL', 'soft/random')                 | 0.981 | 0.986 | 0.984 | 0.991 | 0.985 |
| ('ChEMBL', 'soft/topscore')               | 0.981 | 0.981 | 0.981 | 0.981 | 0.981 |
| ('TPC-DI', 'hard/network')                | 0.934 | 0.943 | 0.911 | 0.88  | 0.808 |
| ('TPC-DI', 'soft/margin')                 | 0.934 | 0.934 | 0.934 | 0.934 | 0.93  |
| ('TPC-DI', 'soft/network')                | 0.934 | 0.952 | 0.96  | 0.968 | 0.98  |
| ('TPC-DI', 'soft/network/no-propagation') | 0.951 | 0.951 | 0.951 | 0.951 | 0.951 |
| ('TPC-DI', 'soft/network/no-selfcorrect') | 0.934 | 0.955 | 0.957 | 0.96  | 0.955 |
| ('TPC-DI', 'soft/network/sticky')         | 0.934 | 0.947 | 0.962 | 0.961 | 0.968 |
| ('TPC-DI', 'soft/random')                 | 0.934 | 0.94  | 0.945 | 0.934 | 0.948 |
| ('TPC-DI', 'soft/topscore')               | 0.934 | 0.934 | 0.934 | 0.934 | 0.952 |

## SIMULATED oracle, error rate 0.2: link F1 vs number of verifier calls (k∈{5,10}, 5 seeds)

|                                           |     0 |    20 |    50 |   100 |   200 |
|:------------------------------------------|------:|------:|------:|------:|------:|
| ('ChEMBL', 'hard/network')                | 0.981 | 0.936 | 0.914 | 0.853 | 0.763 |
| ('ChEMBL', 'soft/margin')                 | 0.981 | 0.974 | 0.978 | 0.991 | 0.989 |
| ('ChEMBL', 'soft/network')                | 0.981 | 0.988 | 0.992 | 0.991 | 0.989 |
| ('ChEMBL', 'soft/network/no-propagation') | 0.977 | 0.977 | 0.977 | 0.977 | 0.977 |
| ('ChEMBL', 'soft/network/no-selfcorrect') | 0.981 | 0.989 | 0.983 | 0.997 | 0.996 |
| ('ChEMBL', 'soft/network/sticky')         | 0.981 | 0.988 | 0.978 | 0.975 | 0.991 |
| ('ChEMBL', 'soft/random')                 | 0.981 | 0.982 | 0.982 | 0.976 | 0.985 |
| ('ChEMBL', 'soft/topscore')               | 0.981 | 0.981 | 0.981 | 0.981 | 0.981 |
| ('TPC-DI', 'hard/network')                | 0.934 | 0.93  | 0.891 | 0.853 | 0.758 |
| ('TPC-DI', 'soft/margin')                 | 0.934 | 0.934 | 0.934 | 0.925 | 0.912 |
| ('TPC-DI', 'soft/network')                | 0.934 | 0.947 | 0.966 | 0.963 | 0.971 |
| ('TPC-DI', 'soft/network/no-propagation') | 0.951 | 0.951 | 0.951 | 0.951 | 0.951 |
| ('TPC-DI', 'soft/network/no-selfcorrect') | 0.934 | 0.95  | 0.949 | 0.946 | 0.948 |
| ('TPC-DI', 'soft/network/sticky')         | 0.934 | 0.942 | 0.936 | 0.936 | 0.95  |
| ('TPC-DI', 'soft/random')                 | 0.934 | 0.935 | 0.918 | 0.913 | 0.95  |
| ('TPC-DI', 'soft/topscore')               | 0.934 | 0.934 | 0.934 | 0.934 | 0.952 |

## GDC, SIMULATED reranker: Hit@1 vs fraction of columns sent to the verifier

|                  |     0.0 |     0.1 |    0.25 |     0.5 |   1.0 |
|:-----------------|--------:|--------:|--------:|--------:|------:|
| (0.0, 'all')     | nan     | nan     | nan     | nan     | 0.868 |
| (0.0, 'margin')  |   0.509 |   0.545 |   0.629 |   0.772 | 0.868 |
| (0.0, 'network') |   0.509 |   0.613 |   0.659 |   0.707 | 0.868 |
| (0.0, 'random')  |   0.509 |   0.538 |   0.599 |   0.701 | 0.868 |
| (0.1, 'all')     | nan     | nan     | nan     | nan     | 0.796 |
| (0.1, 'margin')  |   0.509 |   0.544 |   0.617 |   0.749 | 0.798 |
| (0.1, 'network') |   0.509 |   0.598 |   0.637 |   0.679 | 0.796 |
| (0.1, 'random')  |   0.509 |   0.529 |   0.578 |   0.671 | 0.795 |
| (0.2, 'all')     | nan     | nan     | nan     | nan     | 0.696 |
| (0.2, 'margin')  |   0.509 |   0.532 |   0.594 |   0.693 | 0.693 |
| (0.2, 'network') |   0.509 |   0.586 |   0.614 |   0.618 | 0.696 |
| (0.2, 'random')  |   0.509 |   0.515 |   0.557 |   0.616 | 0.696 |
| (0.3, 'all')     | nan     | nan     | nan     | nan     | 0.606 |
| (0.3, 'margin')  |   0.509 |   0.523 |   0.575 |   0.654 | 0.614 |
| (0.3, 'network') |   0.509 |   0.568 |   0.575 |   0.569 | 0.606 |
| (0.3, 'random')  |   0.509 |   0.508 |   0.522 |   0.568 | 0.607 |
