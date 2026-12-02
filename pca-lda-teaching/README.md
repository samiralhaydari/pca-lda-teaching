# Teaching PCA & LDA with Synthetic Intellect Data

A complete, GitHub-Pages-ready package for teaching **Principal Component Analysis (PCA)** and **Linear Discriminant Analysis (LDA)** to learners with little or no prior machine-learning background (e.g., clinical / health-science students).

The material focuses on **why preprocessing matters**, shows multiple realistic preprocessing steps, then branches into two analysis “forks”:

- **PCA fork** – unsupervised dimensionality reduction / exploration
- **LDA fork** – supervised projection that maximises class separation

## Quick start (view the site)

1. Push this repository to GitHub.
2. Settings → Pages → Source: Deploy from a branch → `main` / `/docs` (or `gh-pages`).
3. The live site will be at `https://<your-username>.github.io/<repo-name>/`.

You can also open `docs/index.html` locally in a modern browser (some features need a local server because of CSV loading; use `python -m http.server` inside `docs/`).

## What is inside

```
pca-lda-teaching/
├── data/
│   └── synthetic_intellect_10k.csv   # 10 000 synthetic people
├── scripts/
│   └── generate_data.py              # reproducible data generator
├── docs/                             # ← GitHub Pages root
│   ├── index.html                    # landing + data story
│   ├── preprocess.html               # interactive preprocessing lab
│   ├── pca.html                      # PCA teaching path
│   ├── lda.html                      # LDA teaching path
│   ├── css/style.css
│   └── js/                           # shared utilities + Plotly helpers
├── notebooks/                        # optional deeper analysis (for the lecturer)
└── README.md
```

## The synthetic data

We generated **10 000 individuals**. Each person has:

- A nationality sampled from a curated list of countries
- An IQ drawn from \(\mathcal{N}(\text{national mean}, 15)\), where the national means are approximate values drawn from public summaries of the Lynn & Becker (2019) national-IQ compilations (and related literature). These figures are used **only** to create realistic between-country structure for teaching; they are not claimed to be definitive real-world measurements.
- Eight further continuous indicators that are moderately-to-strongly correlated with IQ and with one another:
  1. Years of education
  2. Log income
  3. Working-memory score
  4. Processing speed
  5. Vocabulary
  6. Spatial reasoning
  7. Academic achievement
  8. Openness / intellectual curiosity score

Realistic missing values (~3 % on selected columns) and a few extreme outliers are deliberately injected so that preprocessing steps can be demonstrated.

Region labels (East Asia, Europe, Sub-Saharan Africa, …) are also present and serve as natural class labels for the LDA demonstrations.

## Pedagogical flow (recommended for the learner)

1. **Landing page** – understand where the numbers come from and why we need dimensionality reduction.
2. **Preprocessing lab** – missing-value strategies, scaling/standardisation, outlier handling, encoding of categories. Every step is visual and reversible.
3. **PCA path** – covariance vs correlation matrices, eigenvalues/scree plot, loadings, biplots, how many components to keep, reconstruction error.
4. **LDA path** – why LDA is different (uses class labels), between- vs within-class scatter, the projection that maximises separation, comparison with PCA on the same data.

Language is kept deliberately non-jargony; mathematical details appear in expandable “For the curious” boxes.

## Regenerating the data

```bash
python scripts/generate_data.py
```

Requires only `numpy` and `pandas`.

## Licence

MIT. Use freely for teaching. Please retain attribution to the original national-IQ literature when discussing the real-world motivation of the synthetic means.

## Author note

Prepared for a lecturer-in-training helping a clinical-degree student who needs PCA/LDA for a thesis and who has essentially no prior exposure to machine-learning pipelines or tools such as Minitab/SPSS beyond basic descriptives.
