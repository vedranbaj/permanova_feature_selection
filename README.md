# Pairwise PERMANOVA for feature selection

The goal of this project is to explore how pairwise PERMANOVA scores can be used for feature selection. This first version implements the scoring step. It calculates between-group and total sums of squares for each class pair. Then, it standardizes the observed pseudo-F statistic against scores from shuffled labels.

## Files

| File | Contents |
|---|---|
| [PERMANOVA_pairwise.py](PERMANOVA_pairwise.py) | The two scoring functions. |
| [permanova_walkthrough.ipynb](permanova_walkthrough.ipynb) | A worked example using six samples and three features. |

## Run the notebook

Install NumPy and JupyterLab, then launch JupyterLab from the folder containing both files.

```bash
python -m pip install numpy jupyterlab
python -m jupyterlab
```

Open `permanova_walkthrough.ipynb` and run the cells in order. The example uses data defined in the notebook.

## Planned additions

- Rank feature subsets with forward and backward selection.
- Evaluate feature selection on different datasets using nested cross-validation.
- Compare its performance to other methods like mutual information.
