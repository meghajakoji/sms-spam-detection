# SMS Spam Detection

A local, advisory-only SMS classifier using text normalization, stopword filtering,
Porter stemming, TF-IDF features, and Multinomial Naive Bayes.

## Zero-disruption behavior

The classifier reports whether a message is likely spam and includes its predicted
class probability. It does not block, delete, quarantine, or otherwise alter message
delivery. Treat predictions as guidance, not a guarantee.

## Requirements

- Python 3.9+

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train

The included `data\sms.csv` is a small illustrative dataset for demonstrating the
workflow; it is not suitable for production use.

```powershell
python -m sms_spam train --data data\sms.csv --model models\sms_spam.joblib
```

Training prints held-out evaluation metrics, then fits and saves the model using
the full dataset. Keep the saved model from untrusted sources out of your
environment: loading serialized models can execute code.

## Predict

```powershell
python -m sms_spam predict --model models\sms_spam.joblib --text "Congratulations! Claim your prize now"
```

Or classify each non-empty line in a UTF-8 text file:

```powershell
python -m sms_spam predict --model models\sms_spam.joblib --file messages.txt
```

CSV training data must contain `label` and `text` columns. Labels may be
`spam`/`ham` or `1`/`0`, respectively. Rows with empty text or unsupported labels
are rejected with a row-specific error.

## Processing pipeline

1. Normalize Unicode, lowercase, replace URLs and email addresses with markers,
   and remove punctuation and digits.
2. Tokenize, filter English stopwords, and apply NLTK's Porter stemming algorithm.
3. Extract unigram and bigram TF-IDF features.
4. Fit a Multinomial Naive Bayes classifier.

URL/email replacement is only text normalization; there is no URL reputation or
domain analysis.

## Future scope

- Transformer model integration
- Multilingual support
- On-device / edge deployment
- URL and domain analysis
- Telecom gateway integration

Any future gateway integration should preserve the advisory-only behavior unless
an explicit delivery policy is separately approved and tested.

## Limitations

The sample data is synthetic and tiny. It is included to exercise the code, not to
indicate real-world accuracy. Use a sufficiently large, representative and
appropriately consented dataset; evaluate false-positive rates before any
operational use. Training uses a stratified holdout when possible, but metrics on
the sample corpus are not meaningful evidence of production performance.
