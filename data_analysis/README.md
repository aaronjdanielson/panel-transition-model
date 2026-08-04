# Dropout summaries

`dropout.py` writes six prespecified CSV tables from a validated `PanelData`
object:

1. response and permanent dropout by wave;
2. the same table by baseline cannabis status;
3. the same table by baseline medication count;
4. the same table by cohort and baseline cannabis status;
5. medication-count distributions by wave;
6. baseline cannabis composition among respondents by wave.

A missed wave and permanent dropout are not treated as synonyms:

- `n_missing` counts all unobserved outcomes at that wave;
- `n_temporary_miss` counts missing outcomes followed by a later response;
- `n_new_dropout` marks the first wave after the final observed outcome;
- `n_cumulative_dropout` counts participants permanently absent by that wave.

```python
from data_analysis.dropout import write_dropout_tables

write_dropout_tables(
    panel,
    "data_analysis/out",
    cannabis="cannabis_baseline",
    cohort="cohort",
)
```
