# CineSense — Movie Review Sentiment Analyzer

CineSense is a local, Python-based movie-review analytics application. It uses TF-IDF features and scikit-learn classifiers to classify supplied reviews as positive, negative, or neutral when those labels are genuinely present in the training data.

## What it does

- Compares Logistic Regression, Multinomial Naive Bayes, linear SVM, and Random Forest on a held-out split; chooses the best by macro-F1.
- Applies the same HTML removal, lowercase conversion, tokenization, and English stop-word filtering in training and prediction.
- Supports individual predictions, confidence scores, batch CSV analysis, CSV downloads, local SQLite history, dataset analytics, word clouds, confusion matrices, and model comparison.
- Saves trained pipelines and vectorizer artifacts with Joblib. Select a trained algorithm in the sidebar.
- Offers in-dashboard and command-line retraining.

## Labels and dataset

No sample training data or performance numbers are bundled. Add your own genuine movie-review dataset as `dataset/movie_reviews.csv`. The CSV must contain:

| Required information | Accepted column names |
|---|---|
| Review text | `review`, `text`, `review_text`, `content` |
| Sentiment label | `sentiment`, `label`, `rating`, `class` |

Use explicit `positive`, `negative`, and `neutral` labels for a genuine three-class task. Binary `positive`/`negative` datasets remain binary: the app will show and score only the classes actually available, and will not manufacture neutral training examples. For a numeric `rating` column whose maximum is 5, ratings 1–2 map to negative, 3 to neutral, and 4–5 to positive; when its maximum is greater than 5 (a 1–10 scale), ratings 1–4 map to negative, 5–6 to neutral, and 7–10 to positive. For other label columns, `0`/`1` are interpreted as negative/positive, respectively.

The IMDb Large Movie Review Dataset is a widely used **binary** movie-review benchmark. It can be obtained from the [Stanford AI Lab IMDb dataset page](https://ai.stanford.edu/~amaas/data/sentiment/). Convert its labeled `train` and `test` reviews into a CSV with `review` and `sentiment` columns if you want to use it; it does not supply a neutral class. For a three-class model, use a movie-review corpus with real neutral labels or a documented, genuine star-rating dataset and its rating column.

The loader removes blank/unsupported rows and exact duplicate review texts. Each remaining class must contain at least two unique reviews to permit held-out model evaluation. Do not treat validation metrics as a guarantee of performance on new sources or domains.

## Requirements and installation (Windows / VS Code)

1. Install Python 3.11 or newer from [python.org](https://www.python.org/downloads/) and select the option to add Python to PATH. Install [Visual Studio Code](https://code.visualstudio.com/) and its Microsoft Python extension.
2. Open this project folder in VS Code (`File → Open Folder`).
3. Open a terminal in VS Code and create/activate a virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt and run `venv\Scripts\activate.bat`.

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Put the prepared, labeled file at `dataset\movie_reviews.csv`. Ensure its column names and labels follow the schema above. The app does not download data or create fake training examples.
6. Train all four algorithms and save the best selected pipeline:

   ```powershell
   python train_model.py
   ```

7. Launch the dashboard:

   ```powershell
   streamlit run app.py
   ```

8. Run tests:

   ```powershell
   pytest -v
   ```

Optionally predict from a terminal after training:

```powershell
python predict.py "The performances were superb and the story was moving."
```

## Dashboard

Use the sidebar to navigate:

- **Overview:** prediction-history totals and observed sentiment distribution.
- **Sentiment Analyzer:** text input, optional live preview, prediction confidence, and class scores.
- **Batch Analysis:** upload a CSV with a review-text column and download predictions.
- **Data Analytics:** dataset statistics, positive/negative word frequencies, charts, and word clouds.
- **Model Performance:** held-out accuracy, macro precision/recall/F1, confusion matrix, per-class report, and algorithm comparison.
- **Review History:** recent predictions saved to `data\review_history.sqlite3`, with a clear-history action.

Retrain models from the sidebar after replacing the dataset. Predictions and history remain local to the project. Model `.pkl` artifacts and the SQLite database are ignored by Git.

## Project structure

```text
app.py
train_model.py
predict.py
config.py
requirements.txt
dataset/
models/
data/
src/
  preprocessing.py
  model_training.py
  evaluation.py
  prediction.py
  visualization.py
  history.py
tests/
```

## Screenshots

Screenshots can be added here after running the dashboard locally.

## Future improvements

- Add more labeled movie-review corpora and evaluate cross-domain generalization.
- Add configurable preprocessing and explainable token-level insights.
- Track model versions and dataset provenance in a local experiment registry.
- Add optional threshold calibration for uncertain or out-of-domain reviews.
