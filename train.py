import os
import argparse
import torch
import pandas as pd
from PIL import Image
from datasets import Dataset
from transformers import (
    AutoProcessor,
    AutoModel,
    TrainingArguments,
    Trainer,
    DefaultDataCollator,
    EarlyStoppingCallback
)


# =================================================================================
# Custom Trainer Class
# =================================================================================
class CustomClipTrainer(Trainer):
    """
    Custom Trainer to ensure validation loss is correctly calculated and logged.
    Standard Hugging Face Trainer might not log 'eval_loss' automatically for some custom models.
    """

    def compute_loss(self, model, inputs, return_outputs=False):
        outputs = model(**inputs, return_loss=True)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        # Run the standard evaluation loop to get metrics (accuracy, etc.)
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)

        # Manually calculate evaluation loss to ensure it is logged for Early Stopping
        eval_dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        eval_dataloader = self.get_eval_dataloader(eval_dataset)

        # Wrap model for evaluation
        model = self._wrap_model(self.model, training=False, dataloader=eval_dataloader)
        model.eval()

        total_loss = 0
        num_samples = 0

        # Iterate over the validation set to compute loss
        for step, inputs in enumerate(eval_dataloader):
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                loss = self.compute_loss(model, inputs)

            batch_size = next(iter(inputs.values())).size(0)
            total_loss += loss.item() * batch_size
            num_samples += batch_size

        if num_samples > 0:
            average_loss = total_loss / num_samples
            metrics[f"{metric_key_prefix}_loss"] = average_loss

        self.log(metrics)
        return metrics


# =================================================================================
# Data Preprocessing
# =================================================================================
def create_preprocess_fn(processor, image_dir):
    def preprocess_data(examples):
        try:
            # Resolve absolute paths for images
            images = [Image.open(os.path.join(image_dir, path)).convert("RGB") for path in examples["image_path"]]
        except Exception as e:
            print(f"Warning: Error loading image: {e}. Skipping batch.")
            return None

        processed = processor(
            text=examples["caption"],
            images=images,
            return_tensors="pt",
            padding="max_length",
            truncation=True
        )
        return processed

    return preprocess_data


# =================================================================================
# Main Execution Function
# =================================================================================
def main():
    # --- 1. Argument Parsing ---
    parser = argparse.ArgumentParser(description="Fine-tune CLIP model on custom dataset")

    # Path Arguments
    parser.add_argument("--model_name_or_path", type=str, required=True,
                        help="Path to pretrained model or HF Hub ID (e.g., openai/clip-vit-base-patch32)")
    parser.add_argument("--csv_file", type=str, required=True,
                        help="Path to the CSV file containing image filenames and captions")
    parser.add_argument("--image_dir", type=str, required=True, help="Root directory containing the images")
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save the fine-tuned model")

    # Data Arguments
    parser.add_argument("--image_column", type=str, default="filename", help="Column name for image filenames in CSV")
    parser.add_argument("--text_column", type=str, default="text", help="Column name for captions in CSV")
    parser.add_argument("--test_split_size", type=float, default=0.2,
                        help="Proportion of the dataset to include in the test split")

    # Training Hyperparameters
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--eval_batch_size", type=int, default=64, help="Batch size for evaluation")
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="Learning rate")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    parser.add_argument("--warmup_steps", type=int, default=200, help="Warmup steps for scheduler")

    args = parser.parse_args()

    # --- 2. Load Data ---
    print(f"Loading data from {args.csv_file}...")
    df = pd.read_csv(args.csv_file)

    # Create dataset directly without hardcoding paths in dataframe
    # We pass the image_dir to the preprocess function later instead
    dataset = Dataset.from_dict({
        "image_path": df[args.image_column].tolist(),
        "caption": df[args.text_column].tolist()
    })

    dataset_split = dataset.train_test_split(test_size=args.test_split_size, seed=42)
    train_ds = dataset_split["train"]
    eval_ds = dataset_split["test"]

    print(f"Data split: {len(train_ds)} training samples, {len(eval_ds)} validation samples.")

    # --- 3. Load Model & Processor ---
    print(f"Loading model and processor from: {args.model_name_or_path}")
    processor = AutoProcessor.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_name_or_path, trust_remote_code=True)

    # --- 4. Preprocess Datasets ---
    print("Preprocessing datasets...")
    preprocess_fn = create_preprocess_fn(processor, args.image_dir)

    train_dataset = train_ds.map(preprocess_fn, batched=True)
    eval_dataset = eval_ds.map(preprocess_fn, batched=True)

    # Filter out failed loads (None)
    train_dataset = train_dataset.filter(lambda x: x is not None)
    eval_dataset = eval_dataset.filter(lambda x: x is not None)

    # --- 5. Training Arguments ---
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        fp16=True,
        gradient_accumulation_steps=4,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        weight_decay=0.01,
        remove_unused_columns=False,
        logging_dir='./logs',
        logging_steps=10,
    )

    # --- 6. Initialize Trainer ---
    trainer = CustomClipTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DefaultDataCollator(),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)]
    )

    # --- 7. Start Training ---
    print("Starting training...")
    trainer.train()
    print("Training completed.")

    # Save final model
    print(f"Saving best model to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print("Model and processor saved successfully.")


if __name__ == "__main__":
    main()