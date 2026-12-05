import os
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments
from datasets import Dataset
import pandas as pd
from transformers import DataCollatorForLanguageModeling

# Step 1: Load your FAQ dataset from CSV (adjust path if needed)
df = pd.read_excel(os.environ.get("TRAIN_DATA", "data/train_faq.xlsx"))
dataset = Dataset.from_pandas(df)
print('Data loaded')

# Step 2: Initialize Tokenizer and Model
# Load model directly
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("distilbert/distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilbert/distilgpt2")

# Set pad_token to eos_token for GPT-2
tokenizer.pad_token = tokenizer.eos_token

# Step 3: Tokenize the data
def tokenize_function(batch):
    # batched=True passes lists of rows, so build one text per row.
    texts = [f"Question: {q} Answer: {a}"
             for q, a in zip(batch["Question"], batch["Answer"])]
    return tokenizer(texts, truncation=True, max_length=512)

# Pads each batch dynamically and sets padding positions to -100 in the labels.
data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# Step 4: Set up Training Arguments
training_args = TrainingArguments(
    output_dir="./checkpoints_distilGPT",   # Directory to save the model
    per_device_train_batch_size=2,     # Adjust batch size for smaller models
    num_train_epochs=3,                # Number of training epochs
    logging_dir="./logs",              # Directory to save logs
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,                # Limit the number of saved models
    learning_rate=5e-5,                # Lower learning rate
)

# Step 5: Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# Step 6: Start training
print("# Start training")
trainer.train()

# Step 7: Save the model and tokenizer
model.save_pretrained("./fine_tuned_model_distilGPT")
tokenizer.save_pretrained("./fine_tuned_model_distilGPT")
print('Model saved')
