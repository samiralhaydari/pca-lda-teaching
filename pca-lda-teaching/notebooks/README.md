# Optional lecturer notebooks / scripts

The interactive site already performs the core analyses in the browser.
If you prefer a Python / R environment for your own exploration or for generating
publication-quality figures, you can load the same CSV:

```python
import pandas as pd
df = pd.read_csv("../data/synthetic_intellect_10k.csv")
```

Suggested further exercises for the student:

1. Reproduce the PCA loadings table with `sklearn.decomposition.PCA`.
2. Compare LDA (`sklearn.discriminant_analysis.LinearDiscriminantAnalysis`)
   classification accuracy under different preprocessing choices.
3. Add a tenth variable (e.g. a pure noise variable) and watch how the scree plot
   and loadings change.
4. Discuss the ethical and scientific caveats of national-IQ compilations and why
   we treat the synthetic means as pedagogical scaffolding only.
