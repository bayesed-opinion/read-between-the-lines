# Read Between the Lines

Compares three models that guess whether a text was written by a person or by AI.

![The app showing a score from each model](docs/app.png)

**Live demo:** https://read-between-the-lines-rkpzkgwffh8qdz5tlq4uqv.streamlit.app/

Paste a text and the app shows each model's label and confidence. "Explain" uses LIME to show which words mattered. Submitted text is not stored.

## Results

Each model was tested on the same 66,413 texts, 20% of the dataset with duplicates removed.

| Model | Accuracy | F1 | Time per text | Size |
| --- | --- | --- | --- | --- |
| TF-IDF and logistic regression | 82.6% | 0.826 | 0.6 ms | 0.15 MB |
| LSTM | 90.1% | 0.903 | 1.1 ms | 10.3 MB |
| BERT (bert-base-uncased) | 94.5% | 0.945 | 8.0 ms | 440 MB |

The times are for one short sentence on a Kaggle GPU machine. The logistic regression size leaves out its 0.8 MB vocabulary file. The figures come from [notebook 6](research/6_evaluation_suite.ipynb).

### Language models asked directly

Two small language models were also asked to label texts, with three kinds of prompt:

| Model | Question only | Step by step | With examples |
| --- | --- | --- | --- |
| Qwen2 1.5B Instruct | 38% | 52% | 40% |
| Phi-2 | 42% | 48% | 46% |

This test used only 50 texts, and any answer that could not be read counted as "Human". It is too small to rank the models or to compare them with the table above. See [notebook 4](research/4_llm_generalised.ipynb).

## Quick start

You need Python 3.11 or newer and [Git LFS](https://git-lfs.com/). The download is large, because BERT alone is 440 MB.

```bash
git lfs install
git clone https://github.com/bayesed-opinion/read-between-the-lines.git
cd read-between-the-lines
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/cloud_app.py
```

To run the models behind an HTTP API instead:

```bash
pip install -r requirements-api.txt
uvicorn app.backend.main:app            # first terminal
streamlit run app/frontend/app.py       # second terminal
```

The tests use small stand-ins for the models, so they need no model files:

```bash
pip install -r requirements-dev.txt
pytest
```

## Layout

```text
app/inference.py       loads the models, cleans text, predicts and explains
app/ui.py              the page, used by both apps
app/cloud_app.py       app that runs the models itself (the live site)
app/backend/main.py    API
app/frontend/app.py    app that uses the API
models/                trained models (Git LFS)
data/                  dataset (Git LFS)
research/              notebooks, from the baseline to the evaluation
tests/                 tests
docs/                  paper and screenshot
```

The [paper](docs/empirical-study-ai-text-detection-2026.pdf) describes the project as first written. Where its numbers or its comparison with language models differ from this page, use this page.

## Limitations

- A score is a guess, not proof that someone used AI.
- All three models learned from one dataset. They were not tested on text from other sources or newer AI models.
- The LSTM reads 350 tokens, including the empty padding after a short text.
- The LSTM trained for 20 epochs with no validation set. Its training loss fell to 0.02 while test accuracy was 90%, which suggests overfitting.
- BERT was trained and tested on the first 200 tokens of each text, but the app gives it up to 512.

## Licence

The code is under the [MIT licence](LICENSE). The dataset is a copy of [AI Detector Dataset](https://www.kaggle.com/datasets/matejkore/ai-detector-dataset) from Kaggle and keeps its own terms.
