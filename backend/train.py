import pandas as pd

from datasets import Dataset
from sklearn.model_selection import train_test_split

from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)

from preprocess import clean_text

# ==================================
# Load Dataset
# ==================================

print("Loading dataset...")

fake = pd.read_csv("../data/Fake.csv")
real = pd.read_csv("../data/True.csv")

# Reduce dataset size for CPU training
fake = fake.sample(n=1000, random_state=42)
real = real.sample(n=1000, random_state=42)

fake["label"] = 0
real["label"] = 1

df = pd.concat([fake, real], ignore_index=True)

df = df[["text", "label"]]

print(f"Total Samples: {len(df)}")

# ==================================
# Preprocessing
# ==================================

print("Cleaning text...")

df["text"] = df["text"].apply(clean_text)

# ==================================
# Train Test Split
# ==================================

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print(f"Train Size: {len(train_df)}")
print(f"Test Size : {len(test_df)}")

# ==================================
# Convert to HuggingFace Dataset
# ==================================

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# ==================================
# Tokenizer
# ==================================

print("Loading tokenizer...")

tokenizer = BertTokenizer.from_pretrained(
    "bert-base-uncased"
)

def tokenize(batch):

    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

print("Tokenizing training data...")

train_dataset = train_dataset.map(
    tokenize,
    batched=True
)

print("Tokenizing test data...")

test_dataset = test_dataset.map(
    tokenize,
    batched=True
)

# ==================================
# Set Format for PyTorch
# ==================================

train_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)

test_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)

# ==================================
# Load BERT Model
# ==================================

print("Loading BERT model...")

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

# ==================================
# Training Arguments
# Compatible with your version
# ==================================

training_args = TrainingArguments(
    output_dir="../model/results",

    num_train_epochs=2,

    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,

    logging_steps=50,

    save_steps=500,

    overwrite_output_dir=True
)

# ==================================
# Trainer
# ==================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset
)

# ==================================
# Train Model
# ==================================

print("Starting Training...")

trainer.train()

# ==================================
# Save Model
# ==================================

print("Saving model...")

model.save_pretrained(
    "../model/fake_news_model"
)

tokenizer.save_pretrained(
    "../model/fake_news_model"
)

print("=================================")
print("Training Complete")
print("Model saved to:")
print("../model/fake_news_model")
print("=================================")