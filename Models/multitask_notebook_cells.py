# =============================================================================
# MULTITASK LEARNING CHO IELTS SCORE PREDICTION
# =============================================================================
# Copy các cells này vào notebook ver9_PAIC.ipynb để train multitask model
# Thay thế các cells TRAIN DEBERTA-LARGE hiện tại
# =============================================================================

# ===================== CELL 1: IMPORTS & CONFIG =====================
"""
# Chạy cell này trước tiên
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    DebertaV2PreTrainedModel,
    DebertaV2Model,
)

# Config
MODEL_NAME = "microsoft/deberta-v3-large"
MAX_LENGTH = 512
TEST_SIZE = 0.1
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

print("Imports completed!")
print(f"Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")


# ===================== CELL 2: MULTITASK MODEL CLASS =====================
"""
# MultitaskDeberta với Uncertainty Weighting
"""

class MultitaskDeberta(DebertaV2PreTrainedModel):
    """
    DeBERTa model với Multitask Learning cho IELTS score prediction.
    Dự đoán đồng thời: Overall, TR, CC, LR, GRA
    """
    
    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        
        hidden_size = config.hidden_size * 2  # Mean + Max pooling
        
        # Multi-sample Dropout
        self.dropouts = nn.ModuleList([nn.Dropout(0.1 * (i + 1)) for i in range(5)])
        
        # Task-specific heads
        self.tr_head = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1)
        )
        self.cc_head = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1)
        )
        self.lr_head = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1)
        )
        self.gra_head = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1)
        )
        
        # Overall head: features + component predictions
        self.overall_head = nn.Sequential(
            nn.Linear(hidden_size + 4, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 1)
        )
        
        # Learnable task weights (Uncertainty Weighting)
        self.log_vars = nn.Parameter(torch.zeros(5))
        
        self.init_weights()
    
    def feature(self, input_ids, attention_mask):
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        
        # Mean Pooling
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        mean_embeddings = sum_embeddings / sum_mask
        
        # Max Pooling
        hidden_states_for_max = last_hidden_state.clone()
        hidden_states_for_max[input_mask_expanded == 0] = -1e9
        max_embeddings = torch.max(hidden_states_for_max, 1)[0]
        
        return torch.cat([mean_embeddings, max_embeddings], dim=1)
    
    def forward(self, input_ids, attention_mask=None, labels=None,
                label_tr=None, label_cc=None, label_lr=None, label_gra=None, **kwargs):
        
        feature_vector = self.feature(input_ids, attention_mask)
        
        # Component predictions với multi-sample dropout
        tr_preds, cc_preds, lr_preds, gra_preds = [], [], [], []
        for dropout in self.dropouts:
            dropped = dropout(feature_vector)
            tr_preds.append(self.tr_head(dropped))
            cc_preds.append(self.cc_head(dropped))
            lr_preds.append(self.lr_head(dropped))
            gra_preds.append(self.gra_head(dropped))
        
        tr_pred = torch.mean(torch.stack(tr_preds), dim=0)
        cc_pred = torch.mean(torch.stack(cc_preds), dim=0)
        lr_pred = torch.mean(torch.stack(lr_preds), dim=0)
        gra_pred = torch.mean(torch.stack(gra_preds), dim=0)
        
        # Overall prediction: features + detached components
        combined = torch.cat([
            feature_vector, 
            tr_pred.detach(), cc_pred.detach(), lr_pred.detach(), gra_pred.detach()
        ], dim=1)
        
        overall_preds = []
        for dropout in self.dropouts:
            overall_preds.append(self.overall_head(dropout(combined)))
        overall_pred = torch.mean(torch.stack(overall_preds), dim=0)
        
        # Compute loss
        loss = None
        if labels is not None:
            loss_fct = nn.L1Loss()
            
            def avg_loss(preds_list, label):
                if label is None: return torch.tensor(0.0, device=feature_vector.device)
                return sum(loss_fct(p.view(-1), label.view(-1)) for p in preds_list) / len(preds_list)
            
            # Task losses
            task_losses = [
                avg_loss(overall_preds, labels),
                avg_loss(tr_preds, label_tr),
                avg_loss(cc_preds, label_cc),
                avg_loss(lr_preds, label_lr),
                avg_loss(gra_preds, label_gra),
            ]
            
            # Uncertainty weighting
            loss = 0
            for i, task_loss in enumerate(task_losses):
                precision = torch.exp(-self.log_vars[i])
                loss += precision * task_loss + self.log_vars[i]
        
        return (loss, overall_pred) if loss is not None else overall_pred


print("MultitaskDeberta class defined!")


# ===================== CELL 3: HELPER FUNCTIONS =====================
"""
# Helper functions cho training
"""

def clean_text(text):
    if pd.isna(text) or text == "":
        return ""
    text = str(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def post_process_score(score):
    score = np.clip(score, 4.0, 9.0)
    score = np.round(score * 2) / 2
    return score

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    logits = np.squeeze(logits)
    processed_logits = post_process_score(logits)
    mae = mean_absolute_error(labels, processed_logits)
    return {"mae": mae}


# Custom Data Collator cho multitask
class MultitaskDataCollator(DataCollatorWithPadding):
    def __call__(self, features):
        labels_dict = {key: [] for key in ['label', 'label_tr', 'label_cc', 'label_lr', 'label_gra']}
        
        for feature in features:
            for key in list(labels_dict.keys()):
                if key in feature:
                    labels_dict[key].append(feature.pop(key))
        
        batch = super().__call__(features)
        
        for key, values in labels_dict.items():
            if values and values[0] is not None:
                if key == 'label':
                    batch['labels'] = torch.tensor(values, dtype=torch.float)
                else:
                    batch[key] = torch.tensor(values, dtype=torch.float)
        
        return batch


# Custom Trainer với layer-wise LR decay
class MultitaskTrainer(Trainer):
    def create_optimizer(self):
        model = self.model
        no_decay = ["bias", "LayerNorm.weight"]
        lr = self.args.learning_rate
        wd = self.args.weight_decay
        layer_decay = 0.9
        n_layers = model.config.num_hidden_layers
        
        params = []
        
        # Embeddings
        params.append({
            "params": [p for n, p in model.named_parameters() 
                      if "embeddings" in n and not any(nd in n for nd in no_decay)],
            "weight_decay": wd, "lr": lr * (layer_decay ** (n_layers + 1)),
        })
        params.append({
            "params": [p for n, p in model.named_parameters() 
                      if "embeddings" in n and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0, "lr": lr * (layer_decay ** (n_layers + 1)),
        })
        
        # Encoder layers
        for i in range(n_layers):
            ln = f"encoder.layer.{i}."
            params.append({
                "params": [p for n, p in model.named_parameters() 
                          if ln in n and not any(nd in n for nd in no_decay)],
                "weight_decay": wd, "lr": lr * (layer_decay ** (n_layers - i)),
            })
            params.append({
                "params": [p for n, p in model.named_parameters() 
                          if ln in n and any(nd in n for nd in no_decay)],
                "weight_decay": 0.0, "lr": lr * (layer_decay ** (n_layers - i)),
            })
        
        # Task heads
        heads = ["tr_head", "cc_head", "lr_head", "gra_head", "overall_head", "log_vars"]
        params.append({
            "params": [p for n, p in model.named_parameters() 
                      if any(h in n for h in heads) and not any(nd in n for nd in no_decay)],
            "weight_decay": wd, "lr": lr,
        })
        params.append({
            "params": [p for n, p in model.named_parameters() 
                      if any(h in n for h in heads) and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0, "lr": lr,
        })
        
        self.optimizer = AdamW(params, lr=lr, eps=self.args.adam_epsilon)
        return self.optimizer


print("Helper functions defined!")


# ===================== CELL 4: LOAD DATA =====================
"""
# Load và preprocess data
"""

# Load data
TRAIN_FILE = "public_train.csv"  # Thay đường dẫn nếu cần
TEST_FILE = "public_test.csv"

df_train = pd.read_csv(TRAIN_FILE)
df_test = pd.read_csv(TEST_FILE)

print(f"Train samples: {len(df_train)}")
print(f"Test samples: {len(df_test)}")
print(f"Columns: {df_train.columns.tolist()}")

# Preprocess
df_train['essay'] = df_train['essay'].apply(clean_text)
df_train['prompt'] = df_train['prompt'].apply(clean_text)
df_train['image_description'] = df_train['image_description'].apply(clean_text)

df_test['essay'] = df_test['essay'].apply(clean_text)
df_test['prompt'] = df_test['prompt'].apply(clean_text)
df_test['image_description'] = df_test['image_description'].apply(clean_text)

# Rename columns cho multitask
df_train = df_train.rename(columns={
    "Overall": "label",
    "TR": "label_tr",
    "CC": "label_cc",
    "LR": "label_lr",
    "GRA": "label_gra"
})

print("\nLabel statistics:")
print(df_train[['label', 'label_tr', 'label_cc', 'label_lr', 'label_gra']].describe())


# ===================== CELL 5: TOKENIZE =====================
"""
# Tokenize data
"""

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    sep = tokenizer.sep_token
    prompts = [str(p) if pd.notna(p) else "" for p in examples['prompt']]
    img_descs = [str(i) if pd.notna(i) else "" for i in examples["image_description"]]
    essays = [str(e) for e in examples['essay']]
    inputs = [f"{p} {sep} {d} {sep} {e}" for p, d, e in zip(prompts, img_descs, essays)]
    
    return tokenizer(inputs, truncation=True, max_length=MAX_LENGTH, padding="do_not_pad")

# Split train/val
train_df, val_df = train_test_split(
    df_train, test_size=TEST_SIZE, random_state=RANDOM_STATE,
    stratify=df_train['label'].astype(str)
)

print(f"Train: {len(train_df)}, Val: {len(val_df)}")

# Convert to Dataset
train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))

# Tokenize
print("Tokenizing...")
tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)

# Remove columns
cols_remove = ['essay', 'prompt', 'image_description', 'ID']
cols_remove = [c for c in cols_remove if c in tokenized_train.column_names]
tokenized_train = tokenized_train.remove_columns(cols_remove)
tokenized_val = tokenized_val.remove_columns(cols_remove)

print("Tokenization complete!")
print(f"Train features: {tokenized_train.column_names}")


# ===================== CELL 6: TRAIN MULTITASK MODEL =====================
"""
# Train MultitaskDeberta
# Đây là cell chính để training!
"""

# Config
config = AutoConfig.from_pretrained(MODEL_NAME)
config.num_labels = 1

# Load model
model = MultitaskDeberta.from_pretrained(MODEL_NAME, config=config)

# Data collator
data_collator = MultitaskDataCollator(tokenizer=tokenizer)

# Training arguments
# Điều chỉnh các hyperparameters này nếu cần
training_args = TrainingArguments(
    output_dir="./multitask_outputs",
    learning_rate=3e-5,           # LR cho deberta-large
    weight_decay=0.05,
    num_train_epochs=4,
    gradient_accumulation_steps=4,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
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

# TRAIN!
print("="*60)
print("STARTING MULTITASK TRAINING")
print("="*60)
trainer.train()

# Evaluate
eval_results = trainer.evaluate()
print(f"\n🎯 Final Validation MAE: {eval_results['eval_mae']:.4f}")

# Save model
trainer.save_model("./multitask_outputs/final_model")
print("Model saved!")


# ===================== CELL 7: INFERENCE & SUBMISSION =====================
"""
# Tạo submission.csv cho public_test
"""

# Prepare test data
test_dataset = Dataset.from_pandas(df_test.reset_index(drop=True))
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# Save test IDs
test_ids = df_test['ID'].tolist()

# Remove columns
cols_remove = ['essay', 'prompt', 'image_description', 'ID']
cols_remove = [c for c in cols_remove if c in tokenized_test.column_names]
tokenized_test = tokenized_test.remove_columns(cols_remove)

# Predict
print("Running inference...")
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

submission_df.to_csv("submission.csv", index=False)
print("\n✅ Submission saved to submission.csv")
print(submission_df.head(10))
print(f"\nPrediction statistics:")
print(submission_df['Overall'].describe())


# ===================== CELL 8: CLEANUP =====================
"""
# Clean up memory
"""

del model, trainer
gc.collect()
torch.cuda.empty_cache()
print("Memory cleaned!")


# =============================================================================
# ===================== CELL 6-ALT: K-FOLD TRAINING (RECOMMENDED) =====================
# =============================================================================
"""
# Thay thế CELL 6 và CELL 7 bằng cell này nếu muốn dùng K-Fold Cross-Validation
# K-Fold sẽ cho kết quả tốt hơn single split
"""

N_FOLDS = 5
OUTPUT_DIR = "./multitask_outputs"

def train_kfold():
    """K-Fold Cross-Validation Training"""
    from sklearn.model_selection import StratifiedKFold
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Initialize
    oof_predictions = np.zeros(len(df_train))
    test_predictions = np.zeros(len(df_test))
    fold_maes = []
    
    # Stratified K-Fold
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    stratify_labels = df_train['label'].astype(str).values
    
    # Tokenize test once
    test_dataset = Dataset.from_pandas(df_test.reset_index(drop=True))
    tokenized_test = test_dataset.map(tokenize_function, batched=True)
    test_ids = df_test['ID'].tolist()
    cols = ['essay', 'prompt', 'image_description', 'ID']
    cols = [c for c in cols if c in tokenized_test.column_names]
    tokenized_test = tokenized_test.remove_columns(cols)
    
    print("=" * 70)
    print(f"🚀 STARTING {N_FOLDS}-FOLD CROSS-VALIDATION")
    print("=" * 70)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(df_train, stratify_labels)):
        print(f"\n{'='*70}")
        print(f"📂 FOLD {fold + 1}/{N_FOLDS}")
        print(f"{'='*70}")
        
        # Split
        train_fold = df_train.iloc[train_idx].reset_index(drop=True)
        val_fold = df_train.iloc[val_idx].reset_index(drop=True)
        
        # Tokenize
        train_ds = Dataset.from_pandas(train_fold).map(tokenize_function, batched=True)
        val_ds = Dataset.from_pandas(val_fold).map(tokenize_function, batched=True)
        
        cols = ['essay', 'prompt', 'image_description', 'ID']
        cols = [c for c in cols if c in train_ds.column_names]
        train_ds = train_ds.remove_columns(cols)
        val_ds = val_ds.remove_columns(cols)
        
        # Fresh model
        config = AutoConfig.from_pretrained(MODEL_NAME)
        config.num_labels = 1
        model = MultitaskDeberta.from_pretrained(MODEL_NAME, config=config)
        
        fold_dir = f"{OUTPUT_DIR}/fold_{fold+1}"
        
        training_args = TrainingArguments(
            output_dir=fold_dir,
            learning_rate=3e-5,
            weight_decay=0.05,
            num_train_epochs=4,
            gradient_accumulation_steps=4,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="mae",
            greater_is_better=False,
            fp16=True,
            report_to="none",
            save_total_limit=1,
            warmup_ratio=0.1,
        )
        
        data_collator = MultitaskDataCollator(tokenizer=tokenizer)
        
        trainer = MultitaskTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
        )
        
        # Train
        trainer.train()
        
        # Evaluate
        eval_results = trainer.evaluate()
        fold_mae = eval_results['eval_mae']
        fold_maes.append(fold_mae)
        print(f"\n✅ Fold {fold+1} MAE: {fold_mae:.4f}")
        
        # OOF predictions
        val_pred = trainer.predict(val_ds)
        val_preds = val_pred.predictions
        if isinstance(val_preds, tuple):
            val_preds = val_preds[0]
        oof_predictions[val_idx] = np.squeeze(val_preds)
        
        # Test predictions (average across folds)
        test_pred = trainer.predict(tokenized_test)
        test_preds = test_pred.predictions
        if isinstance(test_preds, tuple):
            test_preds = test_preds[0]
        test_predictions += np.squeeze(test_preds) / N_FOLDS
        
        # Cleanup
        del model, trainer
        gc.collect()
        torch.cuda.empty_cache()
    
    # ============ RESULTS ============
    print("\n" + "=" * 70)
    print("📊 K-FOLD RESULTS")
    print("=" * 70)
    
    for i, mae in enumerate(fold_maes):
        print(f"  Fold {i+1}: MAE = {mae:.4f}")
    
    mean_mae = np.mean(fold_maes)
    std_mae = np.std(fold_maes)
    print(f"\n  📈 Mean MAE: {mean_mae:.4f} ± {std_mae:.4f}")
    
    # OOF MAE
    oof_processed = post_process_score(oof_predictions)
    oof_mae = mean_absolute_error(df_train['label'].values, oof_processed)
    print(f"  📊 OOF MAE: {oof_mae:.4f}")
    
    # Create submission
    test_processed = post_process_score(test_predictions)
    submission = pd.DataFrame({
        'ID': test_ids,
        'Overall': test_processed
    })
    submission.to_csv("submission_kfold.csv", index=False)
    print(f"\n💾 Submission saved to submission_kfold.csv")
    print(submission.head(10))
    
    return oof_predictions, test_predictions, fold_maes


# Chạy K-Fold training
# oof_preds, test_preds, fold_maes = train_kfold()

