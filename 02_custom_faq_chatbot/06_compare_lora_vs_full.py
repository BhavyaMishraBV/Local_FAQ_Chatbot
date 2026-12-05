
import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration
)

from peft import PeftModel

from rapidfuzz import fuzz


TEST_DATASET = os.environ.get("TEST_DATA", "data/test_faq.xlsx")

BASE_MODEL = "google/flan-t5-small"

FULL_MODEL_PATH = "./flan_t5_finetuned_faq"

LORA_ADAPTER_PATH = "./flan_t5_lora_faq_LoRA"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Evaluation device:", device)



df = pd.read_excel(TEST_DATASET)

questions = df["Question"].astype(str).tolist()
expected_answers = df["Answer"].astype(str).tolist()

print(f"Loaded {len(questions)} test questions.")



print("\nLoading fully fine-tuned FLAN-T5...")

tokenizer_full = T5Tokenizer.from_pretrained(
    FULL_MODEL_PATH
)

model_full = T5ForConditionalGeneration.from_pretrained(
    FULL_MODEL_PATH
)

model_full.to(device)
model_full.eval()



print("\nLoading FLAN-T5 LoRA model...")

tokenizer_lora = T5Tokenizer.from_pretrained(
    BASE_MODEL
)

base_model = T5ForConditionalGeneration.from_pretrained(
    BASE_MODEL
)

model_lora = PeftModel.from_pretrained(
    base_model,
    LORA_ADAPTER_PATH
)

model_lora.to(device)
model_lora.eval()



def model_output(user_input, tokenizer, model):

    
    input_text = f"Answer the following question in one sentence: {user_input}"

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        padding=True,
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
            num_beams=4
        )

    generated_text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    # Maximum 500 characters
    return generated_text.strip()[:500]


# ==========================================================
# STEP 6: CREATE SCORE LISTS
# ==========================================================

scores_full = []
scores_lora = []

all_results = []


# ==========================================================
# STEP 7: EVALUATE FULL FINE-TUNED MODEL
# ==========================================================

print("\n" + "=" * 60)
print("Evaluating FLAN-T5 Full Fine-Tuning")
print("=" * 60)

for i, (question, expected) in enumerate(
    zip(questions, expected_answers)
):

    generated = model_output(
        question,
        tokenizer_full,
        model_full
    )

    score = fuzz.ratio(
        generated.lower().strip(),
        expected.lower().strip()
    )

    scores_full.append(score)

    all_results.append({
        "Model": "FLAN-T5 Full Fine-Tuning",
        "Question": question,
        "Expected Answer": expected,
        "Generated Answer": generated,
        "Fuzzy Score": score
    })

    print(
        f"Question {i+1}/{len(questions)} | "
        f"Score: {score:.2f}"
    )


# ==========================================================
# STEP 8: EVALUATE LoRA MODEL
# ==========================================================

print("\n" + "=" * 60)
print("Evaluating FLAN-T5 LoRA")
print("=" * 60)

for i, (question, expected) in enumerate(
    zip(questions, expected_answers)
):

    generated = model_output(
        question,
        tokenizer_lora,
        model_lora
    )

    score = fuzz.ratio(
        generated.lower().strip(),
        expected.lower().strip()
    )

    scores_lora.append(score)

    all_results.append({
        "Model": "FLAN-T5 LoRA",
        "Question": question,
        "Expected Answer": expected,
        "Generated Answer": generated,
        "Fuzzy Score": score
    })

    print(
        f"Question {i+1}/{len(questions)} | "
        f"Score: {score:.2f}"
    )


# ==========================================================
# STEP 9: CALCULATE STATISTICS
# ==========================================================

score_lists = {
    "FLAN-T5 Full Fine-Tuning": scores_full,
    "FLAN-T5 LoRA": scores_lora
}

statistics = {}

print("\n\nFLAN-T5 MODEL COMPARISON")
print("=" * 75)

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



results_df = pd.DataFrame(all_results)

results_df.to_excel(
    "flan_lora_comparison_results.xlsx",
    index=False
)

statistics_df = pd.DataFrame(
    statistics
).T

statistics_df.to_excel(
    "flan_lora_comparison_statistics.xlsx"
)

print("\nComparison results saved successfully!")



plt.figure(figsize=(9, 6))

plt.boxplot(
    [
        scores_full,
        scores_lora
    ],
    tick_labels=[
        "FLAN-T5 Full Fine-Tuning",
        "FLAN-T5 LoRA"
    ],
    showmeans=True
)

plt.title("FLAN-T5: Full Fine-Tuning vs LoRA")
plt.ylabel("Fuzzy Match Score (%)")
plt.xlabel("Fine-Tuning Method")

plt.ylim(0, 100)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "flan_lora_comparison_boxplot.png",
    dpi=300
)

plt.show()


plt.figure(figsize=(8, 5))

model_names = list(statistics.keys())

mean_scores = [
    statistics[name]["Mean"]
    for name in model_names
]

plt.bar(
    model_names,
    mean_scores
)

plt.title("FLAN-T5: Average Fuzzy Match Score")
plt.ylabel("Mean Fuzzy Match Score (%)")

plt.ylim(0, 100)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "flan_lora_comparison_mean.png",
    dpi=300
)

plt.show()


del model_full
del model_lora
del base_model

if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("\nFLAN-T5 Full vs LoRA evaluation completed!")
