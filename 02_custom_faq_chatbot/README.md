# Custom FAQ Chatbot Pipeline

A custom model trained on your own question-and-answer pairs, small enough to
run locally. Any small business can use it: write your answers first, then run
the steps below.

## Setup

```
pip install -r ../requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords
```

The NLTK download is a one-time step, and `chatbot.py` only fetches a resource
again if it is missing. The first run also downloads the base models from
Hugging Face. After that everything is cached and runs offline (set
`HF_HUB_OFFLINE=1` to enforce it).

## The steps

1. **Prepare the Q&A dataset.** One question and one one-sentence answer per
   row, in `data/train_faq.xlsx` (columns `Question`, `Answer`), plus a
   held-out `data/test_faq.xlsx`. See [data/README.md](data/README.md).
2. **Train three open-weight models** on the dataset:
   - `01_train_distilgpt2.py`
   - `02_train_tinyllama.py`
   - `03_train_flan_t5_full.py`
3. **Choose the best one** with `04_evaluate_three_models.py`:
   1. Load the test dataset.
   2. Load each model with its tokenizer.
   3. Generate an answer for every test question (500 characters maximum).
   4. Compare each answer with the reference using fuzzy matching.
   5. Keep each model's scores in its own list.
   6. Compute mean, median, interquartile range (IQR) and range.
   7. Plot the comparison.

   The final choice is a manual judgement based on these metrics. FAQ models
   are custom, and only the owner knows which answers matter most, so an
   over-performing average can still miss the questions asked most often.
4. **Compare LoRA with full fine-tuning** on the chosen model
   (`05_train_flan_t5_lora.py`). See [Why LoRA](#why-lora) below.
5. **Validate again** with `06_compare_lora_vs_full.py`, running the same test
   set against the full fine-tune and the LoRA adapters.
6. **Chat.** `chatbot.py` is a terminal chatbot: fuzzy-matched FAQ answers
   first, the LoRA model for everything else.

## Run

From this folder:

```
python 01_train_distilgpt2.py
python 02_train_tinyllama.py
python 03_train_flan_t5_full.py
python 04_evaluate_three_models.py
python 05_train_flan_t5_lora.py
python 06_compare_lora_vs_full.py
python chatbot.py
```

Optional environment variables: `TRAIN_DATA` (default `data/train_faq.xlsx`),
`TEST_DATA` (default `data/test_faq.xlsx`), `ADAPTER_PATH` (default
`./flan_t5_lora_faq_LoRA`).

## Why LoRA

An FAQ dataset is small by nature, often only a few dozen to a few hundred
pairs. The chosen model, FLAN-T5-small, has about 80 million parameters. Updating
every one of them on so little data invites overfitting: the model memorizes the
training answers and, on anything it has not seen, generates confident nonsense.

LoRA freezes the base model and trains only small low-rank adapters on the
attention layers (rank 8, query and value projections). That does two things:

- **It limits how far the model can drift.** With far fewer trainable weights,
  there is less room to memorize a small dataset, and the base model's general
  language ability stays intact.
- **It is much cheaper.** Less memory and shorter training, and the result is a
  small adapter file instead of a full copy of the model.

The comparison in step 5 supported this choice. Trained on the same data with
matching settings, LoRA's mean fuzzy score on the held-out test set was about 47%
higher than the fully fine-tuned model's, and LoRA also came out ahead on every
other metric and in the shape of the score distribution.

Even so, a small model with limited data can still answer unfamiliar questions
poorly. That is why the chatbot puts the fuzzy-matched FAQ layer first and only
falls back to the model when no FAQ answer fits.

## Hardware

| Step | Needs |
|---|---|
| 01 DistilGPT2, 03 FLAN-T5 full, 05 LoRA | Runs on CPU for small datasets; a GPU makes it much faster |
| 02 TinyLlama (1.1B) full fine-tune | A GPU with roughly 20 GB or more of memory; skip it or use LoRA on smaller hardware |
| Chatbot | CPU is fine |

Precision is chosen from the hardware: bf16 where the GPU supports it, fp16 on
older GPUs, and full precision on CPU.

## Reading the comparisons

**What this pipeline is for.** It is a practical search for the model that
suits a small dataset at the lowest resource cost. It is not a controlled
benchmark.

**Choosing among the three models.** All three models see the same training
data, the same test set, the same metric and the same output cap, and padding is
ignored in the training loss for all of them. Each model otherwise keeps a
reasonable recipe for its own type (epochs, learning rate, batch size and
maximum length differ), and the models differ greatly in size on purpose. Treat
step 3 as a way to shortlist a model for your own data, not as a ranking of the
architectures.

**Full fine-tuning vs LoRA.** Both FLAN-T5 scripts use the same tokenization,
the same label masking (padding ignored in the loss), the same data collator,
and the same epochs, batch size and precision setting, so step 5 compares the
two methods on equal footing. LoRA keeps its own adapter settings (rank 8, query
and value layers). This is still a small-dataset, low-resource comparison, not a
general benchmark.

**Fuzzy matching is an example metric, not a verdict.** Fuzzy string matching
scores how similar the wording is, and similar wording does not guarantee a
correct answer. It is used here because it is simple and needs no extra model.
For a stronger check, replace it with a semantic similarity score from an
open-weights embedding model. These work well for small question-answer
mapping tasks and need no training of their own:

- `sentence-transformers/all-MiniLM-L6-v2`
- `sentence-transformers/all-mpnet-base-v2`
- `BAAI/bge-large-en-v1.5`
- `mixedbread-ai/mxbai-embed-large-v1`

A drop-in replacement for `fuzz.ratio` in the two evaluation scripts:

```python
from sentence_transformers import SentenceTransformer, util

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def semantic_score(generated, expected):
    a, b = embedder.encode([generated, expected])
    return float(util.cos_sim(a, b)) * 100
```

Even then, keep the final choice a human judgement. Only you know which
answers matter most.

## Your FAQ layer

Copy `faq_dict_example.py` to `faq_dict.py` and add your own answers. They are
matched first, so common questions get instant, exact replies; anything else
goes to the model.
