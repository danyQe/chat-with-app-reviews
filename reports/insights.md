# Workday insights, August 2023 to November 2024

Labels come from the models in classify.py, so shares are estimates.

## Overview

| reviews | avg_rating | low_rated_pct |
| --- | --- | --- |
| 4115 | 3.06 | 39 |

## Themes

Low-rated means 1 or 2 stars. Themes overlap. external_issues is unreliable (F1 0.17 to 0.32 for this model) and job_applications misses most cases.

| theme | reviews | pct_of_all | pct_of_low_rated | pct_of_high_rated | avg_rating |
| --- | --- | --- | --- | --- | --- |
| usability | 1855 | 45.1 | 73.1 | 17.8 | 2.23 |
| not_related_ux | 1534 | 37.3 | 5.0 | 72.1 | 4.26 |
| stability_and_reliability | 1433 | 34.8 | 61.0 | 11.1 | 2.09 |
| login_access | 1216 | 29.6 | 50.8 | 11.4 | 2.14 |
| external_issues | 427 | 10.4 | 15.9 | 5.4 | 2.38 |
| pay_tax | 401 | 9.7 | 12.0 | 8.8 | 2.89 |
| time_schedule | 392 | 9.5 | 12.9 | 6.9 | 2.68 |
| time_off | 212 | 5.2 | 5.9 | 5.2 | 3.06 |
| enhancement_requests | 189 | 4.6 | 3.3 | 4.7 | 3.20 |
| performance | 163 | 4.0 | 6.7 | 1.5 | 2.17 |
| user_interface | 156 | 3.8 | 6.1 | 2.1 | 2.38 |
| job_applications | 20 | 0.5 | 0.8 | 0.3 | 2.40 |

## Everyday tasks, with and without a login mention

| theme | without_login | rating_without | with_login | rating_with |
| --- | --- | --- | --- | --- |
| pay_tax | 304 | 3.27 | 97 | 1.68 |
| time_off | 161 | 3.45 | 51 | 1.84 |
| time_schedule | 289 | 3.03 | 103 | 1.70 |

## Change: August 2023 to March 2024 against April to November 2024

Share of reviews in percent. A change smaller than its margin (95%) may be chance.

| theme | earlier | later | change | margin |
| --- | --- | --- | --- | --- |
| usability | 45.2 | 45.0 | -0.2 | 3.0 |
| not_related_ux | 37.8 | 36.8 | -0.9 | 3.0 |
| stability_and_reliability | 34.5 | 35.1 | 0.7 | 2.9 |
| login_access | 28.9 | 30.1 | 1.2 | 2.8 |
| time_schedule | 10.2 | 8.9 | -1.3 | 1.8 |
| external_issues | 10.2 | 10.6 | 0.4 | 1.9 |
| pay_tax | 9.8 | 9.7 | 0.0 | 1.8 |
| time_off | 5.2 | 5.1 | -0.1 | 1.4 |
| enhancement_requests | 4.4 | 4.8 | 0.4 | 1.3 |
| performance | 3.9 | 4.0 | 0.1 | 1.2 |
| user_interface | 3.8 | 3.8 | 0.0 | 1.2 |
| job_applications | 0.4 | 0.6 | 0.2 | 0.4 |
