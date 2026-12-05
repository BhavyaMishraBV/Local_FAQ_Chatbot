# for training used LoRA [Low-Rank Adaptation.] for Fine-tuning without changing all parameter.
#50 QA pairs — that's very small for 80M param, so it overfits and generates garbage and throws random answers.
#therefore I am using the combination of NLTK and model trained using Low rank adaptaton on Kakos cluster.
#This is just for the demo, the advanced model is not ready for release yet. WIll be updated soon.

import os
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from fuzzywuzzy import fuzz, process
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
try:
    from faq_dict import faq_dict            # your own private FAQ file
except ImportError:
    from faq_dict_example import faq_dict    # empty template shipped with the repo
from peft import PeftModel

# One-time setup (see README). Downloads only if a resource is missing.
for pkg, path in [("punkt", "tokenizers/punkt"),
                  ("punkt_tab", "tokenizers/punkt_tab"),
                  ("stopwords", "corpora/stopwords")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, quiet=True)

## The following section was for finetuned model and I replaced it with the modified LoRA adapters instead, which is called as follows:
##model_name = "google/flan-t5-small"
##tokenizer = T5Tokenizer.from_pretrained(model_name)
##model = T5ForConditionalGeneration.from_pretrained(model1)

# Original pretrained model
model_name = "google/flan-t5-small"

# Directory containing your trained LoRA adapters
adapter_path = os.environ.get("ADAPTER_PATH", "./flan_t5_lora_faq_LoRA")

# Load tokenizer
tokenizer = T5Tokenizer.from_pretrained(model_name)

# Load original FLAN-T5 model
base_model = T5ForConditionalGeneration.from_pretrained(
    model_name
)

# Attach trained LoRA adapters
model = PeftModel.from_pretrained(
    base_model,
    adapter_path
)

# Set inference mode
model.eval()

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)

print("FLAN-T5 with LoRA adapters loaded successfully!")


stop_words = set(stopwords.words('english'))

def preprocess_input(text):
    words = word_tokenize(text.lower())
    filtered_words = [word for word in words if word not in stop_words and re.match(r'\w+', word)]
    return " ".join(filtered_words)#creating tokens and cleaning stop words.

def get_best_match(user_input):
    processed_input = preprocess_input(user_input)
    lowered_faq_dict = {key.lower(): value for key, value in faq_dict.items()}
    best_match = process.extractOne(
        processed_input, 
        lowered_faq_dict.keys(), 
        scorer=fuzz.token_set_ratio)
    if best_match and best_match[1] > 60:
        return lowered_faq_dict[best_match[0]]
    return None


def use_our_rules(response):
    polite_keywords = ["please", "thank you", "sorry", "thanks"]
    if any(keyword in response.lower() for keyword in polite_keywords):
        response = response + " I'm happy to assist you!"
    if len(response.split()) > 20:
        response = ' '.join(response.split()[:20]) + "..."
    if "game of thrones" in response.lower():
        response = "I'm sorry, but let's focus on helpful and relevant topics!"
    return response


def model_output(user_input):

    input_text =f"Answer the following question in one sentence: {user_input}"

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256
    )

    # Move inputs to the same device as the model
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Generate response
    with torch.no_grad():

        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=100,
            num_return_sequences=1,
            num_beams=4
        )

    generated_text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    generated_text = (
        f"I don't know exactly based on my training, "
        f"but I guess: {generated_text}"
    )

    return use_our_rules(generated_text.strip())






def chatbot_response(user_input):
    response = get_best_match(user_input)

    if response:
        return response
    else:
        return model_output(user_input)


while True:
    user_input = input("You: ")
    if user_input.lower() in ['exit', 'quit']:
        print("Goodbye!")
        break
    response = chatbot_response(user_input)
    print(f"Bot: {response}")
