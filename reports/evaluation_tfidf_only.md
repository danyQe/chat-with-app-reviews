# Classifier evaluation

Trained on 9,361 corpus reviews from 33 apps, without Workday and Dasher. F1 runs from 0 to 1. Labels with few examples have unreliable scores.

## Settings chosen on the training data

| Model | C | Cut-offs, in label order | Macro F1 with 0.5 cut-off | Macro F1 with these |
| --- | ---: | --- | ---: | ---: |
| TF-IDF | 3 | 0.45, 0.51, 0.41, 0.46, 0.50, 0.48, 0.53 | 0.62 | 0.63 |

Both F1 columns are for training apps left out of each fold.

## General labels: 313 Workday reviews from the corpus

| Label | Examples | TF-IDF F1 |
| --- | ---: | ---: |
| usability | 142 | 0.80 |
| performance | 13 | 0.67 |
| user interface | 4 | 0.33 |
| stability & reliability | 98 | 0.74 |
| Enhancement Requests | 9 | 0.50 |
| External Issues | 19 | 0.32 |
| not related ux | 107 | 0.89 |
| Macro average | | 0.61 |

With a fixed 0.5 cut-off, macro F1: TF-IDF 0.62.

## General labels: 337 DoorDash Dasher reviews from the corpus

| Label | Examples | TF-IDF F1 |
| --- | ---: | ---: |
| usability | 88 | 0.52 |
| performance | 19 | 0.54 |
| user interface | 6 | 0.44 |
| stability & reliability | 184 | 0.84 |
| Enhancement Requests | 35 | 0.42 |
| External Issues | 109 | 0.64 |
| not related ux | 49 | 0.80 |
| Macro average | | 0.60 |

With a fixed 0.5 cut-off, macro F1: TF-IDF 0.60.

## Shared labels: 100 own random reviews

| Label | Examples | TF-IDF F1 |
| --- | ---: | ---: |
| performance | 6 | 0.91 |
| user_interface | 8 | 0.50 |
| enhancement_requests | 13 | 0.48 |
| external_issues | 11 | 0.17 |
| Macro average | | 0.51 |

With a fixed 0.5 cut-off, macro F1: TF-IDF 0.54.

## Shared labels: 100 own targeted reviews

| Label | Examples | TF-IDF F1 |
| --- | ---: | ---: |
| performance | 23 | 0.80 |
| user_interface | 19 | 0.58 |
| enhancement_requests | 17 | 0.64 |
| external_issues | 19 | 0.22 |
| Macro average | | 0.56 |

With a fixed 0.5 cut-off, macro F1: TF-IDF 0.53.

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

The rules for Dasher and Okta Verify, and every label on Okta Verify, are untested: no hand-labelled reviews exist for them.
