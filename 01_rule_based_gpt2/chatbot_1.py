import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from transformers import GPT2LMHeadModel, GPT2Tokenizer


# One-time setup (see README). Downloads only if a resource is missing.
for pkg, path in [("punkt", "tokenizers/punkt"),
                  ("punkt_tab", "tokenizers/punkt_tab"),
                  ("stopwords", "corpora/stopwords")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, quiet=True)


lemmatizer = WordNetLemmatizer()


responses = {
    "Hi":"hey there",
    # other general Questions and answers pairs Accirding to your needs.
}


model_name = "gpt2"
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)


def preprocess(sentence):
    tokens = word_tokenize(sentence.lower())
    lemmatized = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(lemmatized)


def get_response(user_input):
    processed = preprocess(user_input)
    for key in responses:
        if key in processed:
            return responses[key]
    return None


def generate_gpt_response(user_input):
    input_ids = tokenizer.encode(user_input, return_tensors='pt')
    output = model.generate(input_ids, max_length=100, num_return_sequences=1, no_repeat_ngram_size=2, pad_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    return apply_rules_to_gpt_response(response)

# Rule-based adjustments for GPT responses
def apply_rules_to_gpt_response(response):
    polite_keywords = ["please", "thank you", "sorry", "thanks"]
    if any(keyword in response.lower() for keyword in polite_keywords):
        response = response + " I'm happy to assist you!"

    if len(response.split()) > 20:
        response = ' '.join(response.split()[:20]) + "..."
    if "game of thrones" in response.lower():
        response = "I'm sorry, but let's focus on helpful and relevant topics!"

    return response


def chatbot_response(user_input):
    rule_based = get_response(user_input)
    if rule_based:
        return rule_based
    else:
        return generate_gpt_response(user_input)


print("Chatbot is running! Type 'quit' to exit.")
while True:
    user_input = input("You: ")
    if user_input.lower() == 'quit':
        print("Bot: See you next time!")
        break
    reply = chatbot_response(user_input)
    print("Bot:", reply)
