"""
Training Script cho Multitask Learning IELTS Score Prediction
=============================================================
Đây là script Python hoàn chỉnh để train MultitaskDeberta model.
Bạn có thể chạy trực tiếp hoặc copy vào notebook.
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
import gc
import re

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import mean_absolute_error
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoConfig,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)

# Import MultitaskDeberta từ file đã tạo
from multitask_model import MultitaskDeberta, MultitaskDebertaSimple


# ==================== CONFIGURATION ====================
MODEL_NAME = "microsoft/deberta-v3-large"  # Hoặc "microsoft/deberta-v3-base"
MAX_LENGTH = 512
TEST_SIZE = 0.1
RANDOM_STATE = 42
N_FOLDS = 5

# Paths
TRAIN_FILE = "public_train.csv"
TEST_FILE = "public_test.csv"
OUTPUT_DIR = "./multitask_outputs"

# Set seeds
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)


# ==================== DATA PREPROCESSING ====================
def clean_text(text):
    """Clean text by removing extra whitespace."""
    if pd.isna(text) or text == "":
        return ""
    text = str(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_and_preprocess_data(train_file, test_file=None):
    """Load và preprocess dữ liệu."""
    df_train = pd.read_csv(train_file)
    
    # Select columns cần thiết
    df_train = df_train[["ID", "prompt", "image_description", "essay", "Overall", "TR", "CC", "LR", "GRA"]]
    
    # Clean text
    df_train['essay'] = df_train['essay'].apply(clean_text)
    df_train['prompt'] = df_train['prompt'].apply(clean_text)
    df_train['image_description'] = df_train['image_description'].apply(clean_text)
    
    # Rename columns cho multitask training
    df_train = df_train.rename(columns={
        "Overall": "label",      # Main label
        "TR": "label_tr",
        "CC": "label_cc", 
        "LR": "label_lr",
        "GRA": "label_gra"
    })
    
    df_test = None
    if test_file and os.path.exists(test_file):
        df_test = pd.read_csv(test_file)
        df_test['essay'] = df_test['essay'].apply(clean_text)
        df_test['prompt'] = df_test['prompt'].apply(clean_text)
        df_test['image_description'] = df_test['image_description'].apply(clean_text)
    
    return df_train, df_test


# ==================== TOKENIZATION ====================
def create_tokenize_function(tokenizer, max_length=512):
    """Tạo tokenize function với tokenizer cụ thể."""
    def tokenize_function(examples):
        sep = tokenizer.sep_token
        prompts = [str(p) if pd.notna(p) else "" for p in examples['prompt']]
        img_descs = [str(i) if pd.notna(i) else "" for i in examples["image_description"]]
        essays = [str(e) for e in examples['essay']]
        
        # Combine: prompt [SEP] image_description [SEP] essay
        inputs = [f"{p} {sep} {d} {sep} {e}" for p, d, e in zip(prompts, img_descs, essays)]
        
        return tokenizer(
            inputs,
            truncation=True,
            max_length=max_length,
            padding="do_not_pad"
        )
    return tokenize_function


# ==================== CUSTOM TRAINER ====================
class MultitaskTrainer(Trainer):
    """Custom Trainer cho Multitask Learning với layer-wise LR decay."""
    
    def create_optimizer(self):
        model = self.model
        no_decay = ["bias", "LayerNorm.weight"]
        
        learning_rate = self.args.learning_rate
        weight_decay = self.args.weight_decay
        layer_decay = 0.9  # Tỷ lệ giảm LR cho mỗi layer
        
        optimizer_grouped_parameters = []
        
        # DeBERTa V3 Large có 24 layers, Base có 12 layers
        n_layers = model.config.num_hidden_layers
        
        # Embeddings (LR thấp nhất)
        optimizer_grouped_parameters.append({
            "params": [p for n, p in model.named_parameters() 
                      if "embeddings" in n and not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
            "lr": learning_rate * (layer_decay ** (n_layers + 1)),
        })
        optimizer_grouped_parameters.append({
            "params": [p for n, p in model.named_parameters() 
                      if "embeddings" in n and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
            "lr": learning_rate * (layer_decay ** (n_layers + 1)),
        })
        
        # Encoder layers
        for layer_i in range(n_layers):
            layer_name = f"encoder.layer.{layer_i}."
            
            optimizer_grouped_parameters.append({
                "params": [p for n, p in model.named_parameters() 
                          if layer_name in n and not any(nd in n for nd in no_decay)],
                "weight_decay": weight_decay,
                "lr": learning_rate * (layer_decay ** (n_layers - layer_i)),
            })
            optimizer_grouped_parameters.append({
                "params": [p for n, p in model.named_parameters() 
                          if layer_name in n and any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
                "lr": learning_rate * (layer_decay ** (n_layers - layer_i)),
            })
        
        # Task heads (LR cao nhất)
        head_keywords = ["tr_head", "cc_head", "lr_head", "gra_head", "overall_head", 
                        "log_vars", "overall_residual"]
        
        optimizer_grouped_parameters.append({
            "params": [p for n, p in model.named_parameters() 
                      if any(h in n for h in head_keywords) and not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
            "lr": learning_rate,
        })
        optimizer_grouped_parameters.append({
            "params": [p for n, p in model.named_parameters() 
                      if any(h in n for h in head_keywords) and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
            "lr": learning_rate,
        })
        
        self.optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=learning_rate,
            eps=self.args.adam_epsilon,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
        )
        return self.optimizer


# ==================== METRICS ====================
def post_process_score(score):
    """Làm tròn điểm đến bội số của 0.5 trong khoảng [4.0, 9.0]."""
    score = np.clip(score, 4.0, 9.0)
    score = np.round(score * 2) / 2
    return score


def compute_metrics(eval_pred):
    """Compute MAE cho evaluation."""
    logits, labels = eval_pred
    logits = np.squeeze(logits)
    processed_logits = post_process_score(logits)
    mae = mean_absolute_error(labels, processed_logits)
    return {"mae": mae}


# ==================== CUSTOM DATA COLLATOR ====================
class MultitaskDataCollator(DataCollatorWithPadding):
    """Data collator hỗ trợ multiple labels cho multitask learning."""
    
    def __call__(self, features):
        # Tách labels ra trước
        labels = {key: [] for key in ['label', 'label_tr', 'label_cc', 'label_lr', 'label_gra']}
        
        for feature in features:
            for key in labels.keys():
                if key in feature:
                    labels[key].append(feature.pop(key))
        
        # Gọi parent collator cho input features
        batch = super().__call__(features)
        
        # Thêm labels vào batch
        for key, values in labels.items():
            if values and values[0] is not None:
                batch[key if key == 'label' else key] = torch.tensor(values, dtype=torch.float)
                # Rename 'label' thành 'labels' cho Trainer compatibility
                if key == 'label':
                    batch['labels'] = batch.pop('label')
        
        return batch


# ==================== TRAINING FUNCTION ====================
def train_multitask_model(
    df_train,
    tokenizer,
    model_name=MODEL_NAME,
    output_dir=OUTPUT_DIR,
    learning_rate=3e-5,
    weight_decay=0.01,
    num_epochs=4,
    batch_size=4,
    gradient_accumulation_steps=4,
    use_simple_model=False,
):
    """
    Train MultitaskDeberta model.
    
    Args:
        df_train: DataFrame với columns [essay, prompt, image_description, label, label_tr, ...]
        tokenizer: HuggingFace tokenizer
        model_name: Pretrained model name
        output_dir: Directory để save model
        learning_rate: Learning rate
        weight_decay: Weight decay
        num_epochs: Số epochs
        batch_size: Batch size per device
        gradient_accumulation_steps: Gradient accumulation steps
        use_simple_model: True để dùng MultitaskDebertaSimple
    
    Returns:
        trainer: Trained trainer object
    """
    # Split train/val
    train_df, val_df = train_test_split(
        df_train,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df_train['label'].astype(str)
    )
    
    # Convert to HuggingFace Dataset
    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))
    
    # Tokenize
    tokenize_fn = create_tokenize_function(tokenizer, MAX_LENGTH)
    
    tokenized_train = train_dataset.map(tokenize_fn, batched=True)
    tokenized_val = val_dataset.map(tokenize_fn, batched=True)
    
    # Remove text columns
    cols_to_remove = ['essay', 'prompt', 'image_description', 'ID']
    cols_to_remove = [c for c in cols_to_remove if c in tokenized_train.column_names]
    tokenized_train = tokenized_train.remove_columns(cols_to_remove)
    tokenized_val = tokenized_val.remove_columns(cols_to_remove)
    
    # Data collator
    data_collator = MultitaskDataCollator(tokenizer=tokenizer)
    
    # Load model
    config = AutoConfig.from_pretrained(model_name)
    config.num_labels = 1
    
    if use_simple_model:
        model = MultitaskDebertaSimple.from_pretrained(model_name, config=config)
        print("Using MultitaskDebertaSimple")
    else:
        model = MultitaskDeberta.from_pretrained(model_name, config=config)
        print("Using MultitaskDeberta with Uncertainty Weighting")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_train_epochs=num_epochs,
        gradient_accumulation_steps=gradient_accumulation_steps,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="mae",
        greater_is_better=False,
        fp16=True,
        report_to="none",
        save_total_limit=2,
        warmup_ratio=0.1,
        logging_steps=50,
    )
    
    # Create trainer
    trainer = MultitaskTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )
    
    # Train
    print("Starting training...")
    trainer.train()
    
    # Evaluate
    eval_results = trainer.evaluate()
    print(f"Validation MAE: {eval_results['eval_mae']:.4f}")
    
    return trainer


# ==================== INFERENCE ====================
def predict_and_create_submission(trainer, df_test, tokenizer, output_file="submission.csv"):
    """
    Chạy inference trên test set và tạo submission file.
    
    Args:
        trainer: Trained Trainer object
        df_test: Test DataFrame
        tokenizer: Tokenizer
        output_file: Output submission file path
    
    Returns:
        submission_df: DataFrame với predictions
    """
    # Prepare test dataset
    test_dataset = Dataset.from_pandas(df_test.reset_index(drop=True))
    
    tokenize_fn = create_tokenize_function(tokenizer, MAX_LENGTH)
    tokenized_test = test_dataset.map(tokenize_fn, batched=True)
    
    # Remove text columns
    cols_to_remove = ['essay', 'prompt', 'image_description']
    cols_to_remove = [c for c in cols_to_remove if c in tokenized_test.column_names]
    if 'ID' in tokenized_test.column_names:
        test_ids = tokenized_test['ID']
        cols_to_remove.append('ID')
    else:
        test_ids = list(range(len(df_test)))
    
    tokenized_test = tokenized_test.remove_columns(cols_to_remove)
    
    # Predict
    predictions = trainer.predict(tokenized_test)
    preds = predictions.predictions
    
    if isinstance(preds, tuple):
        preds = preds[0]
    
    preds = np.squeeze(preds)
    processed_preds = post_process_score(preds)
    
    # Create submission
    submission_df = pd.DataFrame({
        'ID': test_ids,
        'Overall': processed_preds
    })
    
    submission_df.to_csv(output_file, index=False)
    print(f"Submission saved to {output_file}")
    
    return submission_df


# ==================== K-FOLD CROSS-VALIDATION TRAINING ====================
def train_multitask_kfold(
    df_train,
    df_test,
    tokenizer,
    model_name=MODEL_NAME,
    output_dir=OUTPUT_DIR,
    n_folds=5,
    learning_rate=3e-5,
    weight_decay=0.05,
    num_epochs=4,
    batch_size=4,
    gradient_accumulation_steps=4,
    use_simple_model=False,
):
    """
    Train MultitaskDeberta với K-Fold Cross-Validation.
    
    Args:
        df_train: Training DataFrame
        df_test: Test DataFrame (for inference)
        tokenizer: HuggingFace tokenizer
        model_name: Pretrained model name
        output_dir: Directory để save models
        n_folds: Số folds
        learning_rate: Learning rate
        weight_decay: Weight decay
        num_epochs: Số epochs mỗi fold
        batch_size: Batch size per device
        gradient_accumulation_steps: Gradient accumulation steps
        use_simple_model: True để dùng MultitaskDebertaSimple
    
    Returns:
        all_oof_predictions: OOF predictions for training data
        all_test_predictions: Averaged test predictions
        fold_maes: MAE for each fold
    """
    from sklearn.model_selection import StratifiedKFold
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize arrays
    oof_predictions = np.zeros(len(df_train))
    test_predictions = np.zeros(len(df_test)) if df_test is not None else None
    fold_maes = []
    
    # Create folds using stratified split on Overall score
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    
    # Tokenize test data once (for efficiency)
    tokenize_fn = create_tokenize_function(tokenizer, MAX_LENGTH)
    tokenized_test = None
    test_ids = None
    
    if df_test is not None:
        test_dataset = Dataset.from_pandas(df_test.reset_index(drop=True))
        tokenized_test = test_dataset.map(tokenize_fn, batched=True)
        
        cols_to_remove = ['essay', 'prompt', 'image_description']
        cols_to_remove = [c for c in cols_to_remove if c in tokenized_test.column_names]
        if 'ID' in tokenized_test.column_names:
            test_ids = tokenized_test['ID']
            cols_to_remove.append('ID')
        else:
            test_ids = list(range(len(df_test)))
        tokenized_test = tokenized_test.remove_columns(cols_to_remove)
    
    print("=" * 70)
    print(f"🚀 STARTING {n_folds}-FOLD CROSS-VALIDATION TRAINING")
    print("=" * 70)
    
    # Create stratification labels (convert float to string for stratification)
    stratify_labels = df_train['label'].astype(str).values
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(df_train, stratify_labels)):
        print(f"\n{'='*70}")
        print(f"📂 FOLD {fold + 1}/{n_folds}")
        print(f"{'='*70}")
        print(f"Train samples: {len(train_idx)}, Val samples: {len(val_idx)}")
        
        # Split data
        train_df = df_train.iloc[train_idx].reset_index(drop=True)
        val_df = df_train.iloc[val_idx].reset_index(drop=True)
        
        # Convert to Dataset
        train_dataset = Dataset.from_pandas(train_df)
        val_dataset = Dataset.from_pandas(val_df)
        
        # Tokenize
        tokenized_train = train_dataset.map(tokenize_fn, batched=True)
        tokenized_val = val_dataset.map(tokenize_fn, batched=True)
        
        # Remove text columns
        cols_to_remove = ['essay', 'prompt', 'image_description', 'ID']
        cols_to_remove = [c for c in cols_to_remove if c in tokenized_train.column_names]
        tokenized_train = tokenized_train.remove_columns(cols_to_remove)
        tokenized_val = tokenized_val.remove_columns(cols_to_remove)
        
        # Data collator
        data_collator = MultitaskDataCollator(tokenizer=tokenizer)
        
        # Load fresh model cho mỗi fold
        config = AutoConfig.from_pretrained(model_name)
        config.num_labels = 1
        
        if use_simple_model:
            model = MultitaskDebertaSimple.from_pretrained(model_name, config=config)
        else:
            model = MultitaskDeberta.from_pretrained(model_name, config=config)
        
        fold_output_dir = os.path.join(output_dir, f"fold_{fold + 1}")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=fold_output_dir,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            num_train_epochs=num_epochs,
            gradient_accumulation_steps=gradient_accumulation_steps,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="mae",
            greater_is_better=False,
            fp16=True,
            report_to="none",
            save_total_limit=1,
            warmup_ratio=0.1,
            logging_steps=50,
        )
        
        # Create trainer
        trainer = MultitaskTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val,
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
        )
        
        # Train
        print(f"\n🏋️ Training Fold {fold + 1}...")
        trainer.train()
        
        # Evaluate
        eval_results = trainer.evaluate()
        fold_mae = eval_results['eval_mae']
        fold_maes.append(fold_mae)
        print(f"\n✅ Fold {fold + 1} Validation MAE: {fold_mae:.4f}")
        
        # Save predictions for validation set (OOF)
        val_predictions = trainer.predict(tokenized_val)
        val_preds = val_predictions.predictions
        if isinstance(val_preds, tuple):
            val_preds = val_preds[0]
        val_preds = np.squeeze(val_preds)
        oof_predictions[val_idx] = val_preds
        
        # Predict on test set
        if tokenized_test is not None:
            test_pred = trainer.predict(tokenized_test)
            test_preds = test_pred.predictions
            if isinstance(test_preds, tuple):
                test_preds = test_preds[0]
            test_preds = np.squeeze(test_preds)
            test_predictions += test_preds / n_folds  # Average predictions
        
        # Save fold model
        trainer.save_model(os.path.join(fold_output_dir, "best_model"))
        print(f"💾 Fold {fold + 1} model saved to {fold_output_dir}/best_model")
        
        # Cleanup memory
        del model, trainer
        gc.collect()
        torch.cuda.empty_cache()
    
    # ==================== RESULTS SUMMARY ====================
    print("\n" + "=" * 70)
    print("📊 K-FOLD CROSS-VALIDATION RESULTS")
    print("=" * 70)
    
    for i, mae in enumerate(fold_maes):
        print(f"  Fold {i + 1}: MAE = {mae:.4f}")
    
    mean_mae = np.mean(fold_maes)
    std_mae = np.std(fold_maes)
    print(f"\n  📈 Mean MAE: {mean_mae:.4f} ± {std_mae:.4f}")
    
    # Calculate OOF MAE
    processed_oof = post_process_score(oof_predictions)
    oof_mae = mean_absolute_error(df_train['label'].values, processed_oof)
    print(f"  📊 OOF MAE (post-processed): {oof_mae:.4f}")
    
    # Save OOF predictions
    oof_df = pd.DataFrame({
        'ID': df_train['ID'].values,
        'label': df_train['label'].values,
        'prediction': processed_oof
    })
    oof_df.to_csv(os.path.join(output_dir, "oof_predictions.csv"), index=False)
    print(f"\n💾 OOF predictions saved to {output_dir}/oof_predictions.csv")
    
    # Create final submission
    if test_predictions is not None:
        processed_test = post_process_score(test_predictions)
        submission_df = pd.DataFrame({
            'ID': test_ids,
            'Overall': processed_test
        })
        submission_path = os.path.join(output_dir, "submission_kfold.csv")
        submission_df.to_csv(submission_path, index=False)
        print(f"💾 Submission saved to {submission_path}")
        
        print("\n📋 Submission preview:")
        print(submission_df.head(10))
        print(f"\nPrediction statistics:")
        print(submission_df['Overall'].describe())
    
    return oof_predictions, test_predictions, fold_maes


# ==================== MAIN ====================
if __name__ == "__main__":
    print("=" * 60)
    print("Multitask Learning for IELTS Writing Score Prediction")
    print("=" * 60)
    
    # ============ CHỌ N CHẾ ĐỘ TRAINING ============
    USE_KFOLD = True  # Set True để dùng K-Fold, False để dùng single split
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # Load data
    print("Loading data...")
    df_train, df_test = load_and_preprocess_data(TRAIN_FILE, TEST_FILE)
    print(f"Train samples: {len(df_train)}")
    if df_test is not None:
        print(f"Test samples: {len(df_test)}")
    
    if USE_KFOLD:
        # ============ K-FOLD CROSS-VALIDATION (RECOMMENDED) ============
        print("\n🚀 Using K-Fold Cross-Validation Training...")
        oof_preds, test_preds, fold_maes = train_multitask_kfold(
            df_train=df_train,
            df_test=df_test,
            tokenizer=tokenizer,
            model_name=MODEL_NAME,
            output_dir=OUTPUT_DIR,
            n_folds=N_FOLDS,
            learning_rate=3e-5,
            weight_decay=0.05,
            num_epochs=4,
            batch_size=4,
            gradient_accumulation_steps=4,
            use_simple_model=False,
        )
        print(f"\n✅ K-Fold training complete! Mean MAE: {np.mean(fold_maes):.4f}")
        
    else:
        # ============ SINGLE TRAIN/VAL SPLIT ============
        print("\nUsing single train/val split...")
        trainer = train_multitask_model(
            df_train=df_train,
            tokenizer=tokenizer,
            model_name=MODEL_NAME,
            output_dir=OUTPUT_DIR,
            learning_rate=3e-5,
            weight_decay=0.05,
            num_epochs=4,
            batch_size=4,
            gradient_accumulation_steps=4,
            use_simple_model=False,
        )
        
        # Save final model
        trainer.save_model(os.path.join(OUTPUT_DIR, "final_model"))
        print(f"\nModel saved to {OUTPUT_DIR}/final_model")
        
        # Create submission if test data exists
        if df_test is not None:
            print("\nCreating submission...")
            submission = predict_and_create_submission(
                trainer, df_test, tokenizer, 
                output_file="submission.csv"
            )
            print(submission.head())
    
    print("\n🎉 Done!")

