import os
from transformers import LlamaForCausalLM, LlamaTokenizer, Trainer, TrainingArguments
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

# Step 3: Define the tokenization function
def tokenize_function(example):
    # Ensure that 'Question' and 'Answer' are treated as strings
    question = str(example['Question'])  # Convert to string if not already
    answer = str(example['Answer'])      # Convert to string if not already
    
    # Tokenize the inputs
    encoding = tokenizer(
        question + " " + answer, 
        truncation=True, 
        padding="longest", 
        max_length=612  # Changed max_length to 256 for model compatibility
    )
    
    # Set the labels to be the same as the input_ids shifted by one token
    encoding['labels'] = encoding['input_ids'].copy()

    return encoding

# Step 4: Tokenize the dataset
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["Question", "Answer"])

# Step 5: Set up Training Arguments
training_args = TrainingArguments(
    output_dir="./checkpoints_llama",  # Specify output directory for the fine-tuned model
    per_device_train_batch_size=4,    # Batch size
    gradient_accumulation_steps=8,    # Gradient accumulation to reduce memory usage
    learning_rate=2e-4,
    num_train_epochs=3,
    save_strategy="epoch",            # Save model after each epoch
    logging_dir="./logs",             # Log directory
    logging_steps=10,
    bf16=True,                        # Enable bf16 if supported by your GPU
    save_total_limit=2,               # Limit the number of saved models
)

# Step 6: Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# Step 7: Start training
print("# Start training")
trainer.train()

# Step 8: Save the model and tokenizer
model.save_pretrained("./fine_tuned_model_llama") 
tokenizer.save_pretrained("./fine_tuned_model_llama")
print('Model saved')
