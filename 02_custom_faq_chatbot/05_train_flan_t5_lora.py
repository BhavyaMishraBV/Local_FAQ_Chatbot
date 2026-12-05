
import os
import torch
import pandas as pd

from datasets import Dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)


df = pd.read_excel(os.environ.get("TRAIN_DATA", "data/train_faq.xlsx"))

df["input"] = "question: " + df["Question"].astype(str)
df["output"] = df["Answer"].astype(str)

dataset = Dataset.from_pandas(df)

model_name = "google/flan-t5-small"

tokenizer = T5Tokenizer.from_pretrained(model_name)

model = T5ForConditionalGeneration.from_pretrained(
    model_name
)


lora_config = LoraConfig(
    task_type=TaskType.SEQ_2_SEQ_LM,

    r=8,                    # LoRA rank
    lora_alpha=16,          # Scaling factor
    lora_dropout=0.1,       # Dropout

    target_modules=["q", "v"],

    bias="none"
)

# Apply LoRA adapters
model = get_peft_model(model, lora_config)

# Display trainable parameters
model.print_trainable_parameters()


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
    label_ids = labels["input_ids"]

    label_ids = [
        [
            token if token != tokenizer.pad_token_id else -100
            for token in sequence
        ]
        for sequence in label_ids
    ]

    model_inputs["labels"] = label_ids

    return model_inputs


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


training_args = TrainingArguments(
    output_dir="./flan_t5_lora_faq",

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
    push_to_hub=False
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)


print("Starting LoRA fine-tuning...")

trainer.train()


model.save_pretrained("./flan_t5_lora_faq_LoRA")

tokenizer.save_pretrained("./flan_t5_lora_faq_LoRA")

print("LoRA training complete!")
print("Adapters saved to ./flan_t5_lora_faq_LoRA")
