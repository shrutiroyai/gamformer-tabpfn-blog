# GAMformer & TabPFN: Blog Companion Code

Companion code for the blog post: *"The Death of Detective SHAP: How GAMformer and TabPFN Are Solving Customer Mysteries That Post-Hoc Analysis Never Could"*

## Quick Start

```bash
pip install -r requirements.txt
python generate_data.py          # Creates data/flixflow_customers.csv
python 01_shap_baseline.py       # SHAP's limitations
python 02_gamformer.py           # GAM shape functions (inherent interpretability)
python 03_tabpfn.py              # TabPFN instant predictions
python 04_comparison.py          # Head-to-head + generates plots
```

## Dataset: FlixFlow Customers

A synthetic streaming platform churn dataset with **four hidden non-linear patterns**:

| Pattern | What happens | Why SHAP fails |
|---------|-------------|---------------|
| Honeymoon cliff | Binge week 1, drop below 47 min by week 3 → churn | SHAP shows linear "less = bad", misses the threshold |
| Genre death spiral | High diversity early, collapses late → churn | SHAP can't represent the interaction |
| Sunday dropout | Binary hidden trigger (15% of users) | SHAP averages it away |
| Paradoxical bingers | HIGH usage → churn | SHAP assumes more usage = less churn |

## Outputs

Running the scripts generates:
- `output/gam_shape_functions.png` — The smooth curves SHAP never showed you
- `output/three_detectives_comparison.png` — Side-by-side SHAP vs GAM vs TabPFN
