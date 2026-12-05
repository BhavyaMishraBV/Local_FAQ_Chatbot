import os
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from datasets import Dataset
import pandas as pd

# Step 1: Load your dataset
df = pd.read_excel(os.environ.get("TRAIN_DATA", "data/train_faq.xlsx"))

# Format into instruction format
df["input"] = "question: " + df["Question"]
df["output"] = df["Answer"]

# Convert to Huggingface Dataset
dataset = Dataset.from_pandas(df)

# Step 2: Load model and tokenizer
model_name = "google/flan-t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Step 3: Tokenization function
def tokenize_function(example):
    labels = tokenizer(
    example["output"],
    max_length=256,
    padding="max_length",
    truncation=True)

    label_ids = labels["input_ids"]

    labels["input_ids"] = [token if token != tokenizer.pad_token_id else -100
        for token in label_ids]

    model_inputs["labels"] = labels["input_ids"]
    

# Tokenize the dataset
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["Question", "Answer", "input", "output", "__index_level_0__"])

# Step 4: Training arguments
training_args = TrainingArguments(
    output_dir="./flan_t5_finetuned_faq",
    eval_strategy="no",
    learning_rate=2e-4,
    per_device_train_batch_size=4,
    num_train_epochs=5,
    save_strategy="epoch",
    weight_decay=0.01,
    logging_dir="./logs",
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    save_total_limit=2,
    push_to_hub=False,
)

# Step 5: Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# Step 6: Train
print("Starting training 🚀")
trainer.train()

# Step 7: Save the fine-tuned model
model.save_pretrained("./flan_t5_finetuned_faq") 
tokenizer.save_pretrained("./flan_t5_finetuned_faq")
print("Training complete and model saved 🎯")

