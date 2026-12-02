# Project Title

**Identifying Outlier Reviewers on TripAdvisor Using Anomaly Detection**

# Brief Problem Statement

Online travel platforms depend on trustworthy user reviews, but a small number of accounts can distort consumer confidence and venue visibility through extreme, biased, or unusual rating behaviour. This project analyses TripAdvisor reviewer profiles using unsupervised anomaly detection to identify users whose average ratings across museums, parks, restaurants, and nightlife venues deviate from the mainstream baseline.

The analysis uses two complementary methods:

- **Isolation Forest**, which isolates anomalous rating profiles using random partitioning and a fixed contamination rate of 1%.
- **DBSCAN**, which identifies reviewers in low-density regions as noise-based anomalies after feature scaling and parameter tuning.

Because the dataset has no labelled fraud or spam outcome, flagged accounts are treated as **candidates for manual review**, not confirmed fraudulent users. The complete analysis, visualizations, comparison, and report are contained in `analysis.ipynb`.

# Summary of Findings

- The dataset contains **980 reviewers** and four continuous rating features: museum, park, restaurant, and nightlife averages. There are no missing values or duplicate rows.
- All four rating distributions are **right-skewed**: most reviewers rate categories low, while a small tail gives unusually high or uneven ratings.
- **Restaurant ratings show the widest spread**, making them a notable contributor to unusual reviewer profiles.
- **Isolation Forest flagged 10 reviewers (1.0%)** using `contamination=0.01`.
- **DBSCAN flagged 11 reviewers (1.1%)** as density-based noise using the tuned parameters `eps=1.6` and `min_samples=4`.
- **5 reviewers were flagged by both models**, forming the highest-priority group for manual audit.
- **16 reviewers were flagged by at least one model**, giving a manageable review queue for moderation.
- The dominant anomaly pattern is **polarized high-variance rating behaviour**: flagged reviewers often rate some categories extremely high and others low.
- Cross-model comparison shows profile-specific differences: Isolation Forest-only reviewers tend to have very high park and nightlife averages, while DBSCAN-only reviewers show broader but less globally extreme deviations.
- The notebook reports **mean, standard deviation, minimum, and maximum** rating statistics for normal and anomalous groups across both models.
- Since no ground-truth labels are available, validation was performed using anomaly-score ranking, DBSCAN parameter diagnostics, PCA projections, cross-model overlap, and behavioural profile plausibility.

# Detailed Model Findings

## Isolation Forest Profile

| Group        | Users | Museum range | Park range | Restaurant range | Nightlife range | Mean rating | Avg rating std |
| ------------ | ----: | -----------: | ---------: | ---------------: | --------------: | ----------: | -------------: |
| IF anomalies |    10 |    1.51–2.95 |  1.80–3.96 |        1.16–4.62 |       2.37–4.44 |        2.63 |           1.05 |
| Normal       |   970 |    1.34–4.22 |  1.00–4.64 |        1.13–4.12 |       1.15–3.29 |        1.94 |           0.56 |

The flagged group has substantially higher park and nightlife ratings, a higher mean rating, and nearly double the rating variability of the normal group.

## Cross-Model Profile Summary

| Group                 | Users | Museum mean | Park mean | Restaurant mean | Nightlife mean | Mean rating | Avg rating std | Avg rating range |
| --------------------- | ----: | ----------: | --------: | --------------: | -------------: | ----------: | -------------: | ---------------: |
| Flagged by both       |     5 |        2.29 |      2.57 |            2.85 |           3.71 |        2.85 |           0.93 |             2.13 |
| Isolation Forest only |     5 |        1.74 |      3.78 |            1.21 |           2.94 |        2.42 |           1.18 |             2.58 |
| DBSCAN only           |     6 |        3.18 |      2.64 |            1.84 |           1.96 |        2.40 |           0.89 |             1.98 |
| Normal by both        |   964 |        1.88 |      2.34 |            2.01 |           1.51 |        1.94 |           0.56 |             1.23 |

## Anomaly Pattern Counts

| Pattern                       | Reviewers |
| ----------------------------- | --------: |
| Polarized high-variance rater |        14 |
| Nightlife-focused outlier     |         1 |
| Mild deviation                |         1 |

## Validation Note

Precision, recall, and F1-score are not computed because the dataset has no labelled anomaly class. Cross-model agreement is used as a proxy for higher-confidence detection, and all flags should be reviewed manually before any moderation action.

# Repository Contents

- `analysis.ipynb` — complete notebook with EDA, preprocessing, both models, comparison, visualizations, and report.
- `tripadvisor_reviews.csv` — original dataset used for the analysis.
- `README.md` — project overview and summary of findings.

# Conclusion

This project demonstrates how unsupervised machine learning techniques can be used to identify unusual reviewer behaviour on online review platforms.

By applying Isolation Forest and DBSCAN, the project identifies 16 unique reviewers whose rating patterns differ from the majority of users.

The comparison of both algorithms provides useful insights into different types of unusual rating behaviour. However, these results do not establish that the identified reviewers are fraudulent.

Overall, the project highlights the usefulness of anomaly detection in analysing user behaviour and supporting the reliability of online review platforms.
