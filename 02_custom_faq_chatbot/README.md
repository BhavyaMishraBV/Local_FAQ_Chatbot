# Custom FAQ Chatbot Pipeline

A custom model trained on your own question-and-answer pairs, small enough to
run locally. Any small business can use it: write your answers first, then run
the steps below.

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
   (`05_train_flan_t5_lora.py`). LoRA trains small adapters instead of every
   weight, so it is far cheaper in memory and time. It was chosen for being
   the more cost-effective and efficient fit for this task.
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
`./flan_t5_lora_faq_LoRA`). A GPU makes training much faster but is not
required for the small models.

## Your FAQ layer

Copy `faq_dict_example.py` to `faq_dict.py` and add your own answers. They are
matched first, so common questions get instant, exact replies; anything else
goes to the model.
