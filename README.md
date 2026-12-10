# X Sentiment Analysis System

A complete Python project for collecting public X (formerly Twitter) posts, preprocessing text, comparing TF-IDF vectorisation, training three sentiment classifiers, and visualising results.

It also includes a labelled chat-message dataset, a reproducible training/evaluation pipeline, a saved model, and a local browser UI for single-message and batch predictions.

## What the project does

1. Collects posts from X API v2 or loads an existing CSV.
2. Cleans and tokenises text while retaining useful emoji and negation signals.
3. Compares Count and TF-IDF representations.
4. Compares six text classifiers using a stratified holdout.
5. Selects the best classifier using macro F1-score and saves a reusable model.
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
│   ├── cleaned_messages.csv
│   └── chat_dataset.csv
├── models/
│   ├── sentiment_model.json
│   └── metrics.json
├── visualisations/
├── sentiment_engine.py
├── train.py
├── app.py
├── tests/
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

## Train the model and run the UI

The supplied `datasets/chat_dataset.csv` contains 584 labelled messages (`message,sentiment`): 147 negative, 259 neutral, and 178 positive. The training loader validates the columns and labels, removes identical messages, and rejects conflicting sentiment labels. Dataset and evaluation details are generated in `models/metrics.json`.

From the repository root, install dependencies, train, and start the UI:

```powershell
py -m pip install -r requirements.txt
py train.py
py app.py
```

The trainer uses a fixed, stratified 80/20 holdout to compare Multinomial Naive Bayes, Complement Naive Bayes, Logistic Regression, Linear SVM, SGD Classifier, and Random Forest. It selects the highest macro F1, refits that classifier on all labelled rows, and saves `models/sentiment_model.json`. All use the same TF-IDF word unigram/bigram features and text preprocessing. The report in `models/metrics.json` contains each candidate's accuracy, macro metrics, class report, and confusion matrix. The standalone training and inference pipeline uses Python's standard library and does not require native ML extensions.

The UI starts at `http://127.0.0.1:8000`. Choose a timeline such as Science, Technology, Art & Culture, Soccer, Entertainment, Gaming, Business, Politics, Health, Climate, Education, or World News; choose Custom for another topic. Enter comments one per line or upload a CSV; the app detects a `message`, `text`, or `content` column (or uses the first column) and an optional `topic` column. Results show the sentiment mix and comment-level topic evidence. The mood snapshot shows comment totals per sentiment, not numeric class labels. Session-only points and badges reward completed analyses, not prediction accuracy. Confidence scores help compare predictions but are not calibrated probabilities.

With the included dataset and seed, Linear SVM is selected (holdout accuracy 0.917, macro F1 0.907). SGD Classifier scores 0.898/0.891, Logistic Regression 0.889/0.882, Complement Naive Bayes 0.852/0.841, Multinomial Naive Bayes 0.769/0.731, and Random Forest 0.611/0.508 (accuracy/macro F1). These results are from one split of a small, templated dataset and may overstate performance on natural X comments; inspect the per-class report and confusion matrix before relying on predictions.

### Topic-aware predictions and training data

The supplied dataset only has `message,sentiment`; it has no subject/topic labels. The app therefore cannot learn which sentiment belongs to which topic from this dataset alone. If a topic is entered, it only assigns topic sentiment from sentence(s) that explicitly mention the topic and labels that estimate as not topic-supervised. If the topic is absent from the message, topic sentiment is left blank rather than guessed. Overall comment sentiment remains available.

For genuinely topic-conditioned predictions, train on manually or otherwise reliably annotated CSV rows with `topic,message,sentiment` columns. Every row must have a topic. The trainer learns topic/comment pairs and the UI can then score each message against its supplied topic; batch CSV uploads can have a different topic on each row. Do not assign topics or sentiment labels automatically and reuse them as training truth.

The pipeline records LSTM, BERT, DistilBERT, and Sentence Transformer models as not evaluated: PyTorch/Transformers are not installed in the target environment, and 546 deduplicated short messages are not enough to train a reliable neural model from scratch. Pretrained transformer models would require added dependencies, model downloads, and a larger, representative topic-labelled dataset.

Run the focused automated tests with:

```powershell
py -m unittest discover -s tests -v
```

## Optional notebook workflow

Run the notebooks from the repository root when using the optional collection and visualisation workflow:

1. `01_data_collection.ipynb`: collect posts or upload a CSV into `datasets/raw_messages.csv`.
2. `02_data_preprocessing.ipynb`: clean text and write `datasets/cleaned_messages.csv`.
3. `03_text_vectorisation.ipynb`: compare Count and TF-IDF vectorisers and save both fitted objects.
4. `04_model_training.ipynb`: train the classifiers using genuine labelled data.
5. `05_sentiment_visualisation.ipynb`: predict labels for collected posts and create charts.

The preprocessed and visualisation outputs are not model training labels. Collected posts must never be pseudo-labelled and reused as ground truth.

## Labelled training data

The app's training entry point uses `datasets/chat_dataset.csv`. To use another labelled CSV, provide its path:

```powershell
py train.py --dataset datasets\your_labels.csv
```

The CSV must include `message,sentiment` columns, or `topic,message,sentiment` for topic-supervised training. Supported sentiment labels are `positive`, `negative`, and `neutral` (case-insensitive). Specify alternative text/label/topic column names with `--text-column`, `--label-column`, and `--topic-column`.

For notebook-based training, place a genuine labelled CSV in `datasets/` with either:

```text
text,sentiment
"I love this product","Positive"
"This experience is terrible","Negative"
"The update was released today","Neutral"
```

The sentiment column may use `positive`, `negative`, `neutral`, or the exact labels `Positive`, `Negative`, `Neutral`. The training notebook can also map configured source names such as `label`, `text`, and numeric encodings.

The training notebook is configured to read `datasets/chat_dataset.csv` and its `message` and `sentiment` columns. Change these settings to use another source. The included model artifact is generated from this labelled data by the training pipeline.

## Model evaluation and prediction

The standalone training pipeline uses a stratified train/test split, TF-IDF vectorisation, candidate comparison, and macro F1 selection. The training script saves all comparison reports in `models/metrics.json`. The optional notebook workflow compares several scikit-learn models and writes `models/sentiment_model.pkl`.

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
