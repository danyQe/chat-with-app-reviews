# Data quality report

## Load history

| run_id | file_name | rows_read | rows_inserted | rows_existing | rows_quarantined |
| --- | --- | --- | --- | --- | --- |
| 1 | workday-okta-dasher-reviews-2023plus.csv | 16253 | 16253 | 0 | 0 |

## Quarantined rows by reason

None.

## Products

| product | reviews | avg_rating | lowest_rating_pct | median_words | first_day | last_day |
| --- | --- | --- | --- | --- | --- | --- |
| DoorDash - Dasher | 7818 | 2.82 | 29.8 | 49.0 | 2023-01-01 | 2025-04-18 |
| Workday | 7382 | 3.11 | 23.3 | 14.0 | 2023-01-01 | 2025-04-21 |
| Okta Verify | 1053 | 2.05 | 61.7 | 14.0 | 2023-01-02 | 2025-04-19 |

## Text quality

| product | low_detail_pct | possibly_truncated_pct | rating_only | masked |
| --- | --- | --- | --- | --- |
| DoorDash - Dasher | 2.3 | 12.5 | 0 | 0 |
| Okta Verify | 26.3 | 0.8 | 0 | 0 |
| Workday | 19.2 | 1.3 | 0 | 0 |

## Sampling warnings: volume at least double the previous 6-month median

| product | month | reviews | median_reviews | avg_rating | median_words |
| --- | --- | --- | --- | --- | --- |
| DoorDash - Dasher | 2024-11-01 | 471 | 134.0 | 2.35 | 46.0 |
| DoorDash - Dasher | 2024-12-01 | 654 | 136.5 | 2.66 | 40.0 |
| DoorDash - Dasher | 2025-01-01 | 613 | 191.0 | 2.69 | 39.0 |
| DoorDash - Dasher | 2025-02-01 | 879 | 357.0 | 2.67 | 34.0 |
| Okta Verify | 2023-10-01 | 83 | 38.0 | 3.28 | 7.0 |
| Okta Verify | 2024-10-01 | 68 | 34.0 | 2.93 | 8.0 |
| Workday | 2023-07-01 | 418 | 82.0 | 3.15 | 16.0 |
| Workday | 2023-08-01 | 209 | 82.0 | 3.20 | 16.0 |

## Incomplete months (leave out of trends)

| product | month | reviews |
| --- | --- | --- |
| DoorDash - Dasher | 2025-04-01 | 635 |
| Okta Verify | 2025-04-01 | 29 |
| Workday | 2025-04-01 | 363 |
