"""
User Profiling and Segmentation for Advertising

This script is an export of the accompanying notebook.
It performs EDA, feature preprocessing, KMeans clustering, and segment profiling.

Dataset: user_profiles_for_ads.csv (download via tutorial reference in README).
"""


# ---- Code cell 1 ----

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ---- Code cell 2 ----

df = pd.read_csv("user_profiles_for_ads.csv")

print("Shape:", df.shape)
df.head()


# ---- Code cell 3 ----

# Quick overview
df.info()

# Missing values check
df.isnull().sum()

# no null values detected


# ---- Code cell 4 ----

# Clean column names
df.columns = [c.strip() for c in df.columns]

# Ensure numeric columns are numeric (sometimes CSVs read numbers as text)
num_cols = [
    "Likes and Reactions",
    "Followed Accounts",
    "Time Spent Online (hrs/weekday)",
    "Time Spent Online (hrs/weekend)",
    "Click-Through Rates (CTR)",
    "Conversion Rates",
    "Ad Interaction Time (sec)",
]

for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Sanity check after conversion
df[num_cols].isnull().sum()


# ---- Code cell 5 ----

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Demographic Distributions", fontsize=14)

sns.countplot(ax=axes[0, 0], x="Age", data=df)
axes[0, 0].set_title("Age Groups")
axes[0, 0].tick_params(axis="x", rotation=45)

sns.countplot(ax=axes[0, 1], x="Gender", data=df)
axes[0, 1].set_title("Gender")

sns.countplot(ax=axes[1, 0], x="Education Level", data=df)
axes[1, 0].set_title("Education Level")
axes[1, 0].tick_params(axis="x", rotation=45)

sns.countplot(ax=axes[1, 1], x="Income Level", data=df)
axes[1, 1].set_title("Income Level")
axes[1, 1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.show()


# ---- Code cell 6 ----

plt.figure(figsize=(8, 5))
sns.countplot(x="Device Usage", data=df)
plt.title("Device Usage Distribution")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()


# ---- Code cell 7 ----

fig, axes = plt.subplots(3, 2, figsize=(14, 12))
fig.suptitle("Online Behavior and Ad Interaction Metrics", fontsize=14)

sns.histplot(ax=axes[0, 0], data=df, x="Time Spent Online (hrs/weekday)", bins=20, kde=True)
axes[0, 0].set_title("Weekday Online Hours")

sns.histplot(ax=axes[0, 1], data=df, x="Time Spent Online (hrs/weekend)", bins=20, kde=True)
axes[0, 1].set_title("Weekend Online Hours")

sns.histplot(ax=axes[1, 0], data=df, x="Likes and Reactions", bins=20, kde=True)
axes[1, 0].set_title("Likes and Reactions")

sns.histplot(ax=axes[1, 1], data=df, x="Click-Through Rates (CTR)", bins=20, kde=True)
axes[1, 1].set_title("CTR Distribution")

sns.histplot(ax=axes[2, 0], data=df, x="Conversion Rates", bins=20, kde=True)
axes[2, 0].set_title("Conversion Rate Distribution")

sns.histplot(ax=axes[2, 1], data=df, x="Ad Interaction Time (sec)", bins=20, kde=True)
axes[2, 1].set_title("Ad Interaction Time (sec)")

plt.tight_layout()
plt.show()


# ---- Code cell 8 ----

# Split interests and count frequency
# Each user can have multiple interests separated by comma+space
interests_list = df["Top Interests"].dropna().str.split(", ").sum()
interest_counts = Counter(interests_list)

interests_df = (
    pd.DataFrame(interest_counts.items(), columns=["Interest", "Frequency"])
      .sort_values("Frequency", ascending=False)
)

plt.figure(figsize=(10, 6))
sns.barplot(data=interests_df.head(10), x="Frequency", y="Interest")
plt.title("Top 10 User Interests")
plt.tight_layout()
plt.show()


# ---- Code cell 9 ----

# Feature selection: choose variables that relate to ad targeting decisions
# - Demographics: Age, Gender, Income (targeting + messaging)
# - Availability: weekday/weekend time online (scheduling)
# - Engagement: likes/reactions (activity)
# - Responsiveness: CTR (ad click tendency)

# selecting feautures for clustering
features = [
    "Age",
    "Gender",
    "Income Level",
    "Time Spent Online (hrs/weekday)",
    "Time Spent Online (hrs/weekend)",
    "Likes and Reactions",
    "Click-Through Rates (CTR)",
]

# separating the features we want to consider for clustering

X = df[features].copy()

# defining preprocessing for numerical and categorical features
numeric_features = [
    "Time Spent Online (hrs/weekday)",
    "Time Spent Online (hrs/weekend)",
    "Likes and Reactions",
    "Click-Through Rates (CTR)",
]

# combining preprocessing steps
categorical_features = ["Age", "Gender", "Income Level"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)


# ---- Code cell 10 ----

k_values = list(range(2, 9))
inertias = []
sil_scores = []

# Fit small models for different k values
for k in k_values:
    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("kmeans", KMeans(n_clusters=k, random_state=42, n_init=10)),
        ]
    )
    model.fit(X)

    inertias.append(model.named_steps["kmeans"].inertia_)

    # Silhouette score measures how well-separated clusters are:
    # closer to 1 is better, near 0 means overlap, negative means likely wrong clustering.
    X_transformed = model.named_steps["prep"].transform(X)
    sil_scores.append(silhouette_score(X_transformed, model.named_steps["kmeans"].labels_))


# ---- Code cell 11 ----

# Elbow plot (inertia)
plt.figure(figsize=(10, 4))
plt.plot(k_values, inertias, marker="o")
plt.title("Elbow Method: Inertia vs Number of Clusters (k)")
plt.xlabel("k")
plt.ylabel("Inertia (lower is better, but diminishing returns matter)")
plt.tight_layout()
plt.show()


# ---- Code cell 12 ----

# Silhouette plot
plt.figure(figsize=(10, 4))
plt.plot(k_values, sil_scores, marker="o")
plt.title("Silhouette Score vs Number of Clusters (k)")
plt.xlabel("k")
plt.ylabel("Silhouette (higher is better)")
plt.tight_layout()
plt.show()


# ---- Code cell 13 ----

# Choose k (simple rule: reasonable elbow + relatively high silhouette)
best_k = k_values[int(np.argmax(sil_scores))]
print("Suggested k based on silhouette:", best_k)


# ---- Code cell 14 ----

# Show both statistical best and business-chosen k
best_k_stat = k_values[int(np.argmax(sil_scores))]
best_k_business = 4  # chosen using elbow + marketing usefulness

print("Best k by silhouette:", best_k_stat)
print("Chosen k for segmentation (business decision):", best_k_business)


# ---- Code cell 15 ----

# Use best k for business
final_k = best_k_business

final_model = Pipeline(
    steps=[
        ("prep", preprocessor),
        ("kmeans", KMeans(n_clusters=final_k, random_state=42, n_init=10)),
    ]
)

final_model.fit(X)

df["Segment"] = final_model.named_steps["kmeans"].labels_

df["Segment"].value_counts().sort_index()


# ---- Code cell 16 ----

# Segment size plot
plt.figure(figsize=(8, 4))
sns.countplot(x="Segment", data=df, order=sorted(df["Segment"].unique()))
plt.title("Users per Segment")
plt.xlabel("Segment ID")
plt.ylabel("Number of users")
plt.tight_layout()
plt.show()


# ---- Code cell 17 ----

# Numeric profiling: averages per segment
segment_numeric = df.groupby("Segment")[numeric_features].mean()

# Categorical profiling: most common category per segment (safe mode handling)
segment_cats = {}
for col in categorical_features:
    # For each segment, pick the most frequent category
    segment_cats[col] = (
        df.groupby("Segment")[col]
          .agg(lambda s: s.value_counts().index[0] if len(s) > 0 else np.nan)
    )

segment_profile = segment_numeric.copy()
for col, series in segment_cats.items():
    segment_profile[col] = series

segment_profile


# ---- Code cell 18 ----

plt.figure(figsize=(10, 5))
sns.heatmap(segment_numeric, annot=True, fmt=".2f")
plt.title("Segment Numeric Profile (Averages)")
plt.tight_layout()
plt.show()
