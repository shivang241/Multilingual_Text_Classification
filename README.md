# Multilingual Text Classification System

**BCA AI & DS — Semester V — NLP End-Term Project**

This project is designed to classify news text into topic categories across English, Hindi, Bengali and Tamil. It includes data cleaning, Unicode-safe preprocessing, EDA, TF-IDF feature engineering, model training, evaluation and a Streamlit GUI.

## Important project/data note

The code is the project implementation framework. It does **not** include a fabricated training dataset or invented accuracy results. You must add a properly labelled dataset before training and report only the metrics produced by your own run.

### Dataset CSV format

Create `data/multilingual_news.csv` with exactly these columns:

| text | language | category |
|---|---|---|
| India won the cricket match. | en | sports |
| भारत ने क्रिकेट मैच जीता। | hi | sports |
| বাংলাদেশ ক্রিকেট দল জিতেছে। | bn | sports |
| இந்திய அணி போட்டியில் வெற்றி பெற்றது. | ta | sports |

Language codes:
- `en` = English
- `hi` = Hindi
- `bn` = Bengali
- `ta` = Tamil

Use consistent category names across languages. Suggested categories are `politics`, `sports`, `business`, `entertainment`, and `technology`. Only include a category-language combination when you have genuine labelled examples for it. Aim for a balanced dataset; start with a manageable subset and document its actual size and source.

## Dataset research starting points

- L3Cube-IndicNews paper: https://aclanthology.org/2023.icon-1.37/
- L3Cube-IndicNews dataset card: https://huggingface.co/datasets/ayushbagaria17/indic-nlp
- AI4Bharat IndicNLP corpus: https://github.com/AI4Bharat/indicnlp_corpus

**Dataset caution:** L3Cube-IndicNews covers multiple Indic languages and English, but category names and availability differ by language. Inspect each source split and harmonise labels carefully; do not assume every language has every category. Record source, license, mapping decisions and sample counts in your report.

## 1. Create a virtual environment

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

## 2. Prepare the dataset

Place your cleaned and harmonised CSV at:

```text
data/multilingual_news.csv
```

The dataset should contain real labelled text, language code and category. Keep a copy of the original downloaded dataset separately for traceability if its license permits.

## 3. Run EDA

```bash
python eda.py
```

Charts are saved in `outputs/`.

## 4. Train and evaluate

```bash
python train.py
```

This performs Unicode-safe cleaning, an 80/20 stratified train/test split, character n-gram TF-IDF and Logistic Regression. It saves:
- `models/multilingual_classifier.joblib`
- `outputs/evaluation.json`
- `outputs/confusion_matrix.png`
- language and category distribution charts

The evaluation report includes overall metrics and per-language metrics when test examples are available.

## 5. Launch the GUI

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501).

## Methodology

1. **Data cleaning:** remove missing rows, duplicates and empty text.
2. **Text preprocessing:** Unicode NFC normalisation, URL/HTML/noise removal and whitespace normalisation. Indic script characters are preserved.
3. **EDA:** language/category counts, text length and class balance.
4. **Feature engineering:** character-level TF-IDF n-grams (2–5). Character n-grams are useful for multilingual scripts and avoid relying on English-only tokenisation.
5. **Model:** Logistic Regression with balanced class weights.
6. **Evaluation:** accuracy, weighted precision, weighted recall, weighted F1-score, confusion matrix and language-wise metrics.
7. **GUI:** Streamlit text box, automatic/manual language selection and category prediction.

## Limitations

- Language detection can be unreliable for very short text or code-mixed text; manual selection is provided.
- Model quality depends on label quality, category balance and the amount of data in each language.
- A character TF-IDF model is a practical baseline, not a state-of-the-art multilingual transformer.
- Confidence values are model estimates and should not be treated as certainty.

## Suggested GitHub contents

Upload source code, notebooks, README, requirements, screenshots and dataset source/attribution. Do not upload large datasets unless the license permits redistribution. Do not upload private or restricted data.

## Citation

Mirashi, A., Sonavane, S., Lingayat, P., Padhiyar, T., & Joshi, R. (2023). *L3Cube-IndicNews: News-based Short Text and Long Document Classification Datasets in Indic Languages*. Proceedings of ICON 2023. https://aclanthology.org/2023.icon-1.37/
