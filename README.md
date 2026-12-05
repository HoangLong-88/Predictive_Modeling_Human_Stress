# Still — stress-related text classification

Local Flask demo that labels an English passage **Stress** or **Non-stress** and shows which words influenced the prediction. The included model learned from English Reddit posts in Dreaddit. It gives each word a weight (TF–IDF) and uses logistic regression to predict the label. The displayed probability is the model’s raw estimate for that label. Clinical use and use in other languages have yet to be validated.

## Run

From the project folder, run these commands in PowerShell. Create the Python 3.12 environment once.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirement.txt
.\.venv\Scripts\python.exe app.py
```

Open the [local demo](http://127.0.0.1:5000). Select the **Rent** example and click **Inspect language signals** to compare two passages about the same bill.

On Linux or macOS, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` for the remaining commands.

**Frontend option (optional).** By default, the demo serves the classic T08 UI ([templates/index.html](templates/index.html)). An alternate redesign is saved in [templates/index_redesign.html](templates/index_redesign.html) and `static/redesign/`. Switch to it with `--ui redesign` (or set `STILL_UI=redesign`):

```powershell
.\.venv\Scripts\python.exe app.py --ui redesign
```

On Linux or macOS:

```bash
.venv/bin/python app.py --ui redesign
```

## Reproduce training

For a worked example in Vietnamese, start with the [Dreaddit solution notebook](notebooks/loi_giai_dreaddit.ipynb). It trains two classifiers, combines their scores, and traces a correct prediction and a mistake.

**Flask model.** Save the official archive as `data/dreaddit.zip`. Retraining replaces `model/stress_model.joblib` and updates `model/metrics.json`. The original naive Bayes model is kept in `model/stress_model.original.joblib`. [Download Dreaddit](https://www.cs.columbia.edu/~eturcan/data/dreaddit.zip)

```powershell
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\python.exe -m unittest -v test_app.py
```

Training compares 12 configurations. Each gets five turns learning from four parts of the dataset and predicting labels for the fifth. Passages from the same post and exact duplicates stay together. The script picks the configuration with the highest macro-F1 (a score that gives both labels equal weight), then trains it on all 2,838 passages.

**Embedding experiment (optional).** This command compares six configurations on CPU and downloads Dreaddit and the frozen MiniLM encoder on first use. It writes the results to `data/runs/embedding.json`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-experiment.txt
.\.venv\Scripts\python.exe experiment.py
```

Add `--stacking` to the experiment command to try a model that learns how to combine two predictions for the same passage. It saves the comparison with the original word-based model to `data/runs/stacking.json`.

## Audit results

| Official test set (715 passages) | Original naive Bayes | Flask logistic regression |
| --- | ---: | ---: |
| Accuracy | 71.89% | 72.31% |
| Macro-F1 | 0.7113 | 0.7217 |
| Stress precision | 68.18% | 71.54% |
| Stress recall | 85.37% | 76.96% |
| Non-stress recall | 57.51% | 67.34% |

Logistic regression improved macro-F1 and missed more Stress passages. Three test passages also appeared in training. Excluding them gives macro-F1 of 0.7127 for naive Bayes and 0.7232 for logistic regression. [Full metrics and confusion matrices](model/metrics.json)

In a separate experiment on the `assistance` community, readers had labeled 105 passages Stress. The TF–IDF bigram model found 78 of those passages and raised 51 false alarms. Averaging its score with the MiniLM model’s score found **86 of 105** and raised **40 false alarms**. Stacking found **75** and raised **23 false alarms**. The team has yet to check these results on an independent dataset. [Embedding experiment report (Vietnamese)](docs/EMBEDDING.md)
