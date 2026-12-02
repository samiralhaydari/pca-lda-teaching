#!/usr/bin/env python3
"""
Generate 10,000 synthetic individuals with nationality-based IQ
(drawn from approximate Richard Lynn / David Becker national IQ estimates)
plus 8 correlated intellect indicators. Total 9 continuous features for
dimensionality-reduction teaching (PCA / LDA).

National means are approximate compilations from public summaries of
Lynn & Becker (2019) NIQ dataset and related literature. They are used
solely for pedagogical synthetic data generation; they are not presented
as definitive real-world measurements.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

# Curated countries with approximate national mean IQ (Lynn/Becker style)
# and rough population weights for sampling (arbitrary but diverse)
COUNTRIES = [
    # (name, region, mean_iq, sampling_weight)
    ("Japan", "East Asia", 106.5, 8),
    ("South Korea", "East Asia", 102.4, 5),
    ("China", "East Asia", 104.1, 15),
    ("Taiwan", "East Asia", 106.5, 3),
    ("Singapore", "East Asia", 105.9, 2),
    ("Germany", "Europe", 100.7, 8),
    ("Netherlands", "Europe", 100.7, 4),
    ("United Kingdom", "Europe", 99.2, 7),
    ("Finland", "Europe", 101.2, 3),
    ("France", "Europe", 96.7, 6),
    ("United States", "North America", 97.4, 12),
    ("Canada", "North America", 99.5, 4),
    ("Australia", "Oceania", 99.3, 3),
    ("Russia", "Europe/Asia", 96.3, 6),
    ("Brazil", "Latin America", 85.0, 8),  # approx
    ("Mexico", "Latin America", 88.0, 6),
    ("India", "South Asia", 82.0, 12),
    ("Turkey", "Middle East", 89.0, 4),
    ("Egypt", "Middle East/North Africa", 81.0, 5),
    ("Nigeria", "Sub-Saharan Africa", 70.0, 8),
    ("South Africa", "Sub-Saharan Africa", 72.0, 4),
    ("Kenya", "Sub-Saharan Africa", 75.0, 3),
    ("Ghana", "Sub-Saharan Africa", 71.0, 2),
]

N_SAMPLES = 10_000
SD_WITHIN = 15.0  # standard IQ SD

# Feature names (9 total)
FEATURE_NAMES = [
    "iq",                    # 0: primary
    "years_education",       # 1
    "log_income",            # 2  (log of annual income in USD-ish)
    "working_memory",        # 3  (0-100 scale)
    "processing_speed",      # 4  (higher = faster; inverse of RT)
    "vocabulary",            # 5
    "spatial_reasoning",     # 6
    "academic_achievement",  # 7
    "openness_score",        # 8  (curiosity / intellectual openness proxy)
]

def sample_country():
    names, regions, means, weights = zip(*COUNTRIES)
    idx = np.random.choice(len(COUNTRIES), p=np.array(weights) / sum(weights))
    return names[idx], regions[idx], means[idx]


def generate_correlated_features(iq, national_mean):
    """
    Generate the other 8 features conditional on individual IQ.
    Correlations with IQ are realistic (~0.5–0.75).
    Add some national-level residual structure and noise.
    """
    # Residual from national mean (individual deviation)
    residual = (iq - national_mean) / SD_WITHIN

    # Base means that scale gently with national IQ
    edu_base = 8.0 + 0.12 * (national_mean - 80)
    income_base = 8.5 + 0.04 * (national_mean - 80)   # log scale
    wm_base = 50 + 0.6 * (national_mean - 85)
    speed_base = 50 + 0.5 * (national_mean - 85)
    vocab_base = 50 + 0.7 * (national_mean - 85)
    spatial_base = 50 + 0.65 * (national_mean - 85)
    acad_base = 50 + 0.8 * (national_mean - 85)
    open_base = 50 + 0.4 * (national_mean - 85)

    # Individual scores = national base + loading * residual + noise
    years_edu = np.clip(
        edu_base + 2.8 * residual + np.random.normal(0, 2.2), 0, 22
    )
    log_income = income_base + 0.55 * residual + np.random.normal(0, 0.7)
    working_memory = np.clip(
        wm_base + 12 * residual + np.random.normal(0, 10), 5, 100
    )
    processing_speed = np.clip(
        speed_base + 11 * residual + np.random.normal(0, 11), 5, 100
    )
    vocabulary = np.clip(
        vocab_base + 13 * residual + np.random.normal(0, 9), 5, 100
    )
    spatial = np.clip(
        spatial_base + 12.5 * residual + np.random.normal(0, 10), 5, 100
    )
    academic = np.clip(
        acad_base + 14 * residual + np.random.normal(0, 9), 5, 100
    )
    openness = np.clip(
        open_base + 8 * residual + np.random.normal(0, 12), 5, 100
    )

    return [
        years_edu,
        log_income,
        working_memory,
        processing_speed,
        vocabulary,
        spatial,
        academic,
        openness,
    ]


def main():
    rows = []
    for i in range(N_SAMPLES):
        country, region, mean_iq = sample_country()
        # Individual IQ
        iq = np.random.normal(mean_iq, SD_WITHIN)
        iq = np.clip(iq, 40, 160)  # soft bounds

        others = generate_correlated_features(iq, mean_iq)

        row = {
            "id": i + 1,
            "country": country,
            "region": region,
            "national_mean_iq": mean_iq,
            "iq": round(iq, 1),
            "years_education": round(others[0], 1),
            "log_income": round(others[1], 2),
            "working_memory": round(others[2], 1),
            "processing_speed": round(others[3], 1),
            "vocabulary": round(others[4], 1),
            "spatial_reasoning": round(others[5], 1),
            "academic_achievement": round(others[6], 1),
            "openness_score": round(others[7], 1),
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Introduce a realistic amount of missingness & a few outliers for teaching preprocessing
    # ~3% missing on a couple of columns
    for col in ["working_memory", "log_income", "vocabulary"]:
        mask = np.random.rand(len(df)) < 0.03
        df.loc[mask, col] = np.nan

    # A handful of extreme outliers
    outlier_idx = np.random.choice(len(df), size=25, replace=False)
    df.loc[outlier_idx, "processing_speed"] = df.loc[outlier_idx, "processing_speed"] * 2.5

    out_path = Path(__file__).resolve().parent.parent / "data" / "synthetic_intellect_10k.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
    print(df.describe().round(2).to_string())
    print("\nCountry counts (top 10):")
    print(df["country"].value_counts().head(10))
    print("\nRegion counts:")
    print(df["region"].value_counts())


if __name__ == "__main__":
    main()
