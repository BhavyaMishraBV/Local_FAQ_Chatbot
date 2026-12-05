# Local FAQ Chatbot

A reproducible guide to how businesses can build their own local FAQ chatbot
without breaking the bank, and it's all yours: your data, your model, your
machine.

You write the questions and answers once. The pipeline here trains small
open-weight models on them, helps you pick the best one, shrinks the cost of
training with LoRA, and wraps the result in a chatbot that answers common
questions instantly and falls back to the model for the rest.

| Folder | What it is |
|---|---|
| [01_rule_based_gpt2](01_rule_based_gpt2/) | The first version: NLTK rules with a GPT-2 fallback |
| [02_custom_faq_chatbot](02_custom_faq_chatbot/) | The full pipeline: train, evaluate, choose, compress with LoRA, chat |

## Quick start

```
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords
cd 02_custom_faq_chatbot
```

Then follow the numbered steps in [its README](02_custom_faq_chatbot/README.md).
The NLTK data and the base models download once; after that it runs offline.

## Your data stays yours

No training data, test data, or trained models are in this repository. Create
your own question and answer pairs (see
[faq_dict_example.py](02_custom_faq_chatbot/faq_dict_example.py) and
[data/README.md](02_custom_faq_chatbot/data/README.md)), train locally, and
nothing leaves your machine.
