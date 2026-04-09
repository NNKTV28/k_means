# House Grouping System — K-Means Clustering

Classify California houses by region and median income using K-Means, then train a supervised model on the generated clusters.

## Dataset

California Housing (1990 census) — 20,640 block groups.

**Selected features:** Latitude, Longitude, MedInc

## Approach

1. **K-Means (k=6):** Unsupervised clustering to group houses into 6 geographic-economic regions
2. **Supervised model:** Random Forest trained on K-Means labels to replicate clustering for fast inference

## Results

| Step | Metric | Value |
|---|---|---|
| K-Means (k=6) | Silhouette Score (test) | 0.3987 |
| Logistic Regression | Test Accuracy | 98.79% |
| KNN (k=5) | Test Accuracy | ~99% |
| Random Forest | Test Accuracy | Best |
| Gradient Boosting | Test Accuracy | ~99% |

## Project Structure

```
├── data/raw/housing.csv
├── models/kmeans_housing.pkl
├── models/supervised_housing.pkl
├── models/scaler_housing.pkl
├── src/explore.ipynb
├── src/app.py
└── README.md
```
