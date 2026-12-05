
import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM
)

from rapidfuzz import fuzz


# ==========================================================
# STEP 1: CONFIGURATION
# ==========================================================

TEST_DATASET = os.environ.get("TEST_DATA", "data/test_faq.xlsx")

MODEL_CONFIGS = {
    "DistilGPT": {
        "path": "./fine_tuned_model_distilGPT",
        "type": "causal"
    },

    "Llama": {
        "path": "./fine_tuned_model_llama",
        "type": "causal"
    },

    "FLAN-T5": {
        "path": "./flan_t5_finetuned_faq",
        "type": "seq2seq"
    }
}

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Evaluation device:", device)


# ==========================================================
# STEP 2: LOAD TEST DATASET
# ==========================================================

df = pd.read_excel(TEST_DATASET)

questions = df["Question"].astype(str).tolist()
expected_answers = df["Answer"].astype(str).tolist()

print(f"Loaded {len(questions)} test questions.")


# ==========================================================
# STEP 3: MODEL LOADING FUNCTION
# ==========================================================

def load_model(model_path, model_type):

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    if model_type == "causal":

        model = AutoModelForCausalLM.from_pretrained(
            model_path
        )

        # GPT-style models sometimes lack a padding token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model.config.pad_token_id = tokenizer.pad_token_id

    else:

        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path
        )

    model.to(device)
    model.eval()

    return tokenizer, model


# ==========================================================
# STEP 4: MODEL OUTPUT FUNCTION
# ==========================================================

def model_output(user_input, tokenizer, model, model_type):

    input_text = (
        f"Answer the following question in one sentence: "
        f"{user_input}"
    )

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            num_return_sequences=1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

    # Causal models generate the prompt AND the answer.
    # Remove the original prompt before decoding.

    if model_type == "causal":

        generated_tokens = outputs[0][
            inputs["input_ids"].shape[1]:
        ]

    else:

        generated_tokens = outputs[0]

    generated_text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    # Hard limit: 500 characters
    generated_text = generated_text.strip()[:500]

    return generated_text


# ==========================================================
# STEP 5: FUZZY MATCH EVALUATION
# ==========================================================

scores_distilgpt = []
scores_llama = []
scores_flan = []

all_results = []

score_lists = {
    "DistilGPT": scores_distilgpt,
    "Llama": scores_llama,
    "FLAN-T5": scores_flan
}


# ==========================================================
# STEP 6: RUN EVALUATION FOR ALL THREE MODELS
# ==========================================================

for model_name, config in MODEL_CONFIGS.items():

    print("\n" + "=" * 60)
    print(f"Evaluating: {model_name}")
    print("=" * 60)

    tokenizer, model = load_model(
        config["path"],
        config["type"]
    )

    scores = score_lists[model_name]

    for i, (question, expected) in enumerate(
        zip(questions, expected_answers)
    ):

        # Generate answer
        generated = model_output(
            question,
            tokenizer,
            model,
            config["type"]
        )

        # Fuzzy matching score (0-100)
        score = fuzz.ratio(
            generated.lower().strip(),
            expected.lower().strip()
        )

        scores.append(score)

        all_results.append({
            "Model": model_name,
            "Question": question,
            "Expected Answer": expected,
            "Generated Answer": generated,
            "Fuzzy Score": score
        })

        print(
            f"Question {i+1}/{len(questions)} | "
            f"Score: {score:.2f}"
        )

    print(f"{model_name} evaluation complete.")

    # Free memory before loading next model
    del model
    del tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==========================================================
# STEP 7: CALCULATE STATISTICS
# ==========================================================

print("\n\nMODEL EVALUATION STATISTICS")
print("=" * 75)

statistics = {}

for model_name, scores in score_lists.items():

    scores = np.array(scores)

    mean_score = np.mean(scores)
    median_score = np.median(scores)

    q1 = np.percentile(scores, 25)
    q3 = np.percentile(scores, 75)

    iqr = q3 - q1

    min_score = np.min(scores)
    max_score = np.max(scores)

    score_range = max_score - min_score

    statistics[model_name] = {
        "Mean": mean_score,
        "Median": median_score,
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Minimum": min_score,
        "Maximum": max_score,
        "Range": score_range
    }

    print(f"\n{model_name}")
    print(f"Mean:       {mean_score:.2f}")
    print(f"Median:     {median_score:.2f}")
    print(f"Q1:         {q1:.2f}")
    print(f"Q3:         {q3:.2f}")
    print(f"IQR:        {iqr:.2f}")
    print(f"Minimum:    {min_score:.2f}")
    print(f"Maximum:    {max_score:.2f}")
    print(f"Range:      {score_range:.2f}")


# ==========================================================
# STEP 8: SAVE RESULTS
# ==========================================================

results_df = pd.DataFrame(all_results)

results_df.to_excel(
    "three_model_evaluation_results.xlsx",
    index=False
)

statistics_df = pd.DataFrame(
    statistics
).T

statistics_df.to_excel(
    "three_model_evaluation_statistics.xlsx"
)

print("\nEvaluation results saved successfully!")


# ==========================================================
# STEP 9: VISUALIZATION - BOXPLOT
# ==========================================================

plt.figure(figsize=(10, 6))

plt.boxplot(
    [
        scores_distilgpt,
        scores_llama,
        scores_flan
    ],
    tick_labels=[
        "DistilGPT",
        "Llama",
        "FLAN-T5"
    ],
    showmeans=True
)

plt.title("Fuzzy Match Score Distribution Across Models")
plt.ylabel("Fuzzy Match Score (%)")
plt.xlabel("Fine-Tuned Models")

plt.ylim(0, 100)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "three_model_boxplot.png",
    dpi=300
)

plt.show()


# ==========================================================
# STEP 10: VISUALIZATION - MEAN SCORES
# ==========================================================

plt.figure(figsize=(9, 5))

model_names = list(statistics.keys())

mean_scores = [
    statistics[name]["Mean"]
    for name in model_names
]

plt.bar(
    model_names,
    mean_scores
)

plt.title("Average Fuzzy Match Score by Model")
plt.ylabel("Mean Fuzzy Match Score (%)")
plt.xlabel("Fine-Tuned Models")

plt.ylim(0, 100)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "three_model_mean_scores.png",
    dpi=300
)

plt.show()

print("\nAll evaluations and visualizations completed!")
