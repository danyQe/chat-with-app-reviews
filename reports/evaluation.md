# Classifier evaluation

Trained on 9,361 corpus reviews from 33 apps, without Workday and Dasher. F1 runs from 0 to 1. Labels with few examples have unreliable scores.

## Settings chosen on the training data

| Model | C | Cut-offs, in label order | Macro F1 with 0.5 cut-off | Macro F1 with these |
| --- | ---: | --- | ---: | ---: |
| TF-IDF | 3 | 0.45, 0.51, 0.41, 0.46, 0.50, 0.48, 0.53 | 0.62 | 0.63 |
| Embeddings | 1 | 0.40, 0.82, 0.87, 0.47, 0.75, 0.59, 0.63 | 0.56 | 0.61 |

Both F1 columns are for training apps left out of each fold.

## General labels: 313 Workday reviews from the corpus

| Label | Examples | TF-IDF F1 | Embeddings F1 |
| --- | ---: | ---: | ---: |
| usability | 142 | 0.80 | 0.75 |
| performance | 13 | 0.67 | 0.80 |
| user interface | 4 | 0.33 | 0.31 |
| stability & reliability | 98 | 0.74 | 0.78 |
| Enhancement Requests | 9 | 0.50 | 0.42 |
| External Issues | 19 | 0.32 | 0.34 |
| not related ux | 107 | 0.89 | 0.88 |
| Macro average | | 0.61 | 0.61 |

Embeddings minus TF-IDF, macro F1: +0.00 (95% interval -0.05 to +0.06).

With a fixed 0.5 cut-off, macro F1: TF-IDF 0.62, Embeddings 0.50.

## Shared labels: 100 own random reviews

| Label | Examples | TF-IDF F1 | Embeddings F1 |
| --- | ---: | ---: | ---: |
| performance | 6 | 0.91 | 0.73 |
| user_interface | 8 | 0.50 | 0.71 |
| enhancement_requests | 13 | 0.48 | 0.44 |
| external_issues | 11 | 0.17 | 0.27 |
| Macro average | | 0.51 | 0.54 |

Embeddings minus TF-IDF, macro F1: +0.03 (95% interval -0.13 to +0.17).

With a fixed 0.5 cut-off, macro F1: TF-IDF 0.54, Embeddings 0.46.

## Shared labels: 100 own targeted reviews

| Label | Examples | TF-IDF F1 | Embeddings F1 |
| --- | ---: | ---: | ---: |
| performance | 23 | 0.80 | 0.75 |
| user_interface | 19 | 0.58 | 0.54 |
| enhancement_requests | 17 | 0.64 | 0.50 |
| external_issues | 19 | 0.22 | 0.47 |
| Macro average | | 0.56 | 0.57 |

Embeddings minus TF-IDF, macro F1: +0.00 (95% interval -0.10 to +0.11).

With a fixed 0.5 cut-off, macro F1: TF-IDF 0.53, Embeddings 0.61.

## Workday themes, keyword rules: 100 own random reviews

| Theme | Examples | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| login_access | 26 | 1.00 | 0.88 | 0.94 |
| time_schedule | 12 | 0.78 | 0.58 | 0.67 |
| pay_tax | 18 | 0.94 | 0.89 | 0.91 |
| time_off | 7 | 1.00 | 1.00 | 1.00 |
| job_applications | 3 | 1.00 | 0.33 | 0.50 |
| Macro average | | | | 0.80 |

## Workday themes, keyword rules: 100 own targeted reviews

| Theme | Examples | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| login_access | 31 | 0.93 | 0.90 | 0.92 |
| time_schedule | 33 | 0.93 | 0.79 | 0.85 |
| pay_tax | 29 | 1.00 | 0.86 | 0.93 |
| time_off | 22 | 1.00 | 0.86 | 0.93 |
| job_applications | 9 | 1.00 | 0.44 | 0.62 |
| Macro average | | | | 0.85 |

Targeted reviews were found by keyword, so rules look better on them than they are.
