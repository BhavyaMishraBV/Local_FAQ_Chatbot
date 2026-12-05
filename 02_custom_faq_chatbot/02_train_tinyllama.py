import os
import torch
from transformers import (
    LlamaForCausalLM,
    LlamaTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset
import pandas as pd

# Step 1: Load the Excel data into a pandas DataFrame
df = pd.read_excel(os.environ.get("TRAIN_DATA", "data/train_faq.xlsx"))
dataset = Dataset.from_pandas(df)
print('Data loaded')

# Step 2: Initialize the Tokenizer and Model
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = LlamaTokenizer.from_pretrained(model_name)
model = LlamaForCausalLM.from_pretrained(
    model_name,
    device_map='auto'  # Ensure model is loaded to the correct device (GPU/CPU)
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Step 3: Define the tokenization function
def tokenize_function(batch):
    # batched=True passes lists of rows, so build one text per row.
    texts = [f"{q} {a}" for q, a in zip(batch["Question"], batch["Answer"])]
    return tokenizer(texts, truncation=True, max_length=612)

# Step 4: Tokenize the dataset
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["Question", "Answer"])

# Pads each batch dynamically and sets padding positions to -100 in the labels.
data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

# Precision: bf16 where the GPU supports it, fp16 on older GPUs, fp32 on CPU
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
use_fp16 = torch.cuda.is_available() and not use_bf16

# Step 5: Set up Training Arguments
training_args = TrainingArguments(
    output_dir="./checkpoints_llama",  # Specify output directory for checkpoints
    per_device_train_batch_size=4,    # Batch size
    gradient_accumulation_steps=8,    # Gradient accumulation to reduce memory usage
    learning_rate=2e-4,
    num_train_epochs=3,
    save_strategy="epoch",            # Save model after each epoch
    logging_dir="./logs",             # Log directory
    logging_steps=10,
    bf16=use_bf16,                    # bf16 only if the GPU supports it
    fp16=use_fp16,                    # otherwise fp16 on older GPUs; fp32 on CPU
    save_total_limit=2,               # Limit the number of saved models
)

# Step 6: Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# Step 7: Start training
print("# Start training")
trainer.train()

# Step 8: Save the model and tokenizer
model.save_pretrained("./fine_tuned_model_llama")
tokenizer.save_pretrained("./fine_tuned_model_llama")
print('Model saved')
