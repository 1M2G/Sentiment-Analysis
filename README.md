# X Sentiment Analysis System

A complete Python project for collecting public X (formerly Twitter) posts, preprocessing text, comparing TF-IDF vectorisation, training three sentiment classifiers, and visualising results.

## What the project does

1. Collects posts from X API v2 or loads an existing CSV.
2. Cleans and tokenises text while retaining useful emoji and negation signals.
3. Compares Count and TF-IDF representations.
4. Trains Multinomial Naive Bayes, Logistic Regression, and Linear SVM models.
5. Selects the best model using macro F1-score and saves a reusable pipeline.
6. Produces sentiment charts and word clouds.

## Project structure

```text
Sentiment-Analysis/
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_text_vectorisation.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_sentiment_visualisation.ipynb
├── datasets/
│   ├── raw_messages.csv
│   └── cleaned_messages.csv
├── models/
├── visualisations/
├── requirements.txt
└── README.md
```

## Installation

### Windows PowerShell

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name sentiment-analysis --display-name "Sentiment Analysis"
jupyter notebook
```

If PowerShell blocks virtual environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### macOS, Linux, or Google Colab

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In Colab, run `%pip install -r /content/requirements.txt` after mounting or uploading this repository.

## X API configuration

Create a developer account and obtain an X API bearer token. Use a local `.env` file:

```text
X_BEARER_TOKEN=your_bearer_token
```

Never commit `.env` or place a real token in a notebook. The collection notebook first checks `X_BEARER_TOKEN`, then Google Colab Secrets under `X_BEARER_TOKEN`.

The API notebook accepts search keywords, hashtags, phrases, time boundaries, and a post limit. It retrieves post text, IDs, dates, author IDs, languages, and public engagement fields permitted by your API access.

CSV collection is supported when API access is unavailable. It accepts flexible column names and normalises them to `post_id`, `text`, `created_at`, `author_id`, `lang`, and engagement fields.

## Notebook execution order

Run each notebook from the repository root:

1. `01_data_collection.ipynb`: collect posts or upload a CSV into `datasets/raw_messages.csv`.
2. `02_data_preprocessing.ipynb`: clean text and write `datasets/cleaned_messages.csv`.
3. `03_text_vectorisation.ipynb`: compare Count and TF-IDF vectorisers and save both fitted objects.
4. `04_model_training.ipynb`: train the classifiers using genuine labelled data.
5. `05_sentiment_visualisation.ipynb`: predict labels for collected posts and create charts.

The preprocessed and visualisation outputs are not model training labels. Collected posts must never be pseudo-labelled and reused as ground truth.

## Labelled training data

Place a genuine labelled CSV in `datasets/` with either:

```text
text,sentiment
"I love this product","Positive"
"This experience is terrible","Negative"
"The update was released today","Neutral"
```

The sentiment column may use `positive`, `negative`, `neutral`, or the exact labels `Positive`, `Negative`, `Neutral`. The training notebook can also map configured source names such as `label`, `text`, and numeric encodings.

Set `LABELLED_DATA_PATH` in the notebook and configure `TEXT_COLUMN`, `LABEL_COLUMN`, and `LABEL_MAPPING`. Obtain an appropriately licensed public dataset or manually annotate a representative sample. No fake training dataset or fake `.pkl` file is included.

## Model selection and prediction

The training notebook uses a stratified train/test split, pipeline-based TF-IDF vectorisation, and macro F1 for model selection. It prints and saves confusion matrices and classification reports. It writes `models/sentiment_model.pkl` only after at least two classes and a successful split are present.

```python
import joblib

model = joblib.load("models/sentiment_model.pkl")
model.predict(["I really loved this update"])
```

The saved object is an sklearn Pipeline containing TF-IDF and the selected classifier, so no separate vectoriser is required for prediction.

## Visualisation interpretation

- **Pie/bar charts:** overall share and count of each category.
- **Frequent words:** repeated terms within the analysed corpus.
- **Word clouds:** category-specific word prominence, not separate statistical evidence.
- **Time trend:** category proportions or counts over available dates.

Word clouds are generated only when text exists for a category. Data quality, query bias, sarcasm, and mixed-language posts can affect interpretation.

## Limitations

- X API access and historical search limits vary by account.
- Automatic predictions can misclassify sarcasm, slang, irony, and mixed-language text.
- Emoji conversion is deliberately lightweight; commercial systems may use a multilingual emoji-aware transformer.
- Current notebooks use traditional machine learning rather than large language models.
- Results depend strongly on representative, genuinely labelled training data.

## Google Colab

1. Upload or mount this repository.
2. Change to the project root.
3. Install `requirements.txt`.
4. Upload the raw CSV or configure `X_BEARER_TOKEN` in Colab Secrets.
5. Run the notebooks in numbered order.
6. Download generated CSVs, models, and visualisations if needed.
