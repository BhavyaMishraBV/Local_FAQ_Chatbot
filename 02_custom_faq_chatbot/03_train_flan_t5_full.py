import os
import torch
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from datasets import Dataset
import pandas as pd

# Step 1: Load your dataset
df = pd.read_excel(os.environ.get("TRAIN_DATA", "data/train_faq.xlsx"))

# Format into instruction format
df["input"] = "question: " + df["Question"].astype(str)
df["output"] = df["Answer"].astype(str)

# Convert to Huggingface Dataset
dataset = Dataset.from_pandas(df)

# Step 2: Load model and tokenizer
model_name = "google/flan-t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Step 3: Tokenization function (same as the LoRA script)
def tokenize_function(example):
    model_inputs = tokenizer(
        example["input"],
        max_length=256,
        padding="max_length",
        truncation=True
    )
    labels = tokenizer(
        example["output"],
        max_length=256,
        padding="max_length",
        truncation=True
    )
    # Ignore padding tokens when calculating loss
    model_inputs["labels"] = [
        [token if token != tokenizer.pad_token_id else -100 for token in sequence]
        for sequence in labels["input_ids"]
    ]
    return model_inputs

# Tokenize the dataset
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset.column_names
)

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    label_pad_token_id=-100
)

# Step 4: Training arguments
training_args = TrainingArguments(
    output_dir="./flan_t5_finetuned_faq",
    eval_strategy="no",
    learning_rate=2e-4,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=1,
    num_train_epochs=5,
    save_strategy="epoch",
    save_total_limit=2,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=10,
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    report_to="none",
    push_to_hub=False,
)

# Step 5: Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# Step 6: Train
print("Starting training 🚀")
trainer.train()

# Step 7: Save the fine-tuned model
model.save_pretrained("./flan_t5_finetuned_faq")
tokenizer.save_pretrained("./flan_t5_finetuned_faq")
print("Training complete and model saved 🎯")
