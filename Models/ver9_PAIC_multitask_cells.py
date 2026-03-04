# =============================================================================
# HƯỚNG DẪN TÍCH HỢP MULTITASK LEARNING VÀO ver9_PAIC.ipynb
# =============================================================================
# 
# File này chứa các CELLS CẦN THAY THẾ trong notebook ver9_PAIC.ipynb
# Mỗi phần được đánh dấu rõ cell nào cần thay thế
#
# QUAN TRỌNG: Giữ nguyên khung sườn notebook, chỉ thay đổi nội dung các cells
# =============================================================================


# =============================================================================
# CELL: IMPORTS (Thêm vào cell có "Setup Complete" - khoảng dòng 155)
# Thêm dòng sau vào cuối cell imports:
# =============================================================================
"""
THÊM VÀO CUỐI CELL IMPORTS (không xóa code cũ):
"""
import torch.nn.functional as F
from torch.optim import AdamW

# Thêm config cho Multitask
N_FOLDS = 5
USE_MULTITASK = True  # Set False để quay lại single-task


# =============================================================================
# CELL: THAY THẾ class CustomDeberta (khoảng dòng 1206 trong notebook)
# =============================================================================
"""
THAY THẾ HOÀN TOÀN class CustomDeberta bằng MultitaskDeberta:
"""

class MultitaskDeberta(DebertaV2PreTrainedModel):
    """
    MULTITASK DeBERTa - Dự đoán đồng thời:
    - Overall score (main target)
    - TR (Task Response)
    - CC (Coherence and Cohesion)
    - LR (Lexical Resource)
    - GRA (Grammatical Range and Accuracy)
    
    Tối ưu hóa:
    - Mean + Max Pooling
    - Multi-Sample Dropout (5 dropouts)
    - Uncertainty Weighting cho task losses
    - MLP Fusion cho Overall prediction
    """
    
    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        
        # Hidden size sau concat Mean + Max pooling
        hidden_size = config.hidden_size * 2
        
        # Multi-Sample Dropout (5 tỷ lệ khác nhau)
        self.dropouts = nn.ModuleList([nn.Dropout(0.1 * (i + 1)) for i in range(5)])
        
        # ========== TASK-SPECIFIC HEADS ==========
        # Mỗi head dự đoán 1 điểm thành phần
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
        
        # ========== OVERALL HEAD (MLP Fusion) ==========
        # Kết hợp pooled features + 4 component predictions
        self.overall_head = nn.Sequential(
            nn.Linear(hidden_size + 4, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 1)
        )
        
        # ========== UNCERTAINTY WEIGHTING ==========
        # Learnable log variances cho 5 tasks: [overall, tr, cc, lr, gra]
        self.log_vars = nn.Parameter(torch.zeros(5))
        
        self.init_weights()

    def feature(self, input_ids, attention_mask):
        """Extract features với Mean + Max Pooling"""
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
        """
        Forward pass với Multitask predictions
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            labels: Overall score labels (main target)
            label_tr, label_cc, label_lr, label_gra: Component score labels
        """
        feature_vector = self.feature(input_ids, attention_mask)

        # ========== COMPONENT PREDICTIONS với Multi-Sample Dropout ==========
        tr_preds, cc_preds, lr_preds, gra_preds = [], [], [], []
        for dropout in self.dropouts:
            dropped = dropout(feature_vector)
            tr_preds.append(self.tr_head(dropped))
            cc_preds.append(self.cc_head(dropped))
            lr_preds.append(self.lr_head(dropped))
            gra_preds.append(self.gra_head(dropped))

        # Average predictions từ 5 dropouts
        tr_pred = torch.mean(torch.stack(tr_preds), dim=0)
        cc_pred = torch.mean(torch.stack(cc_preds), dim=0)
        lr_pred = torch.mean(torch.stack(lr_preds), dim=0)
        gra_pred = torch.mean(torch.stack(gra_preds), dim=0)

        # ========== OVERALL PREDICTION (MLP Fusion) ==========
        # Kết hợp features + detached component predictions
        combined = torch.cat([
            feature_vector,
            tr_pred.detach(), cc_pred.detach(), lr_pred.detach(), gra_pred.detach()
        ], dim=1)

        overall_preds = []
        for dropout in self.dropouts:
            overall_preds.append(self.overall_head(dropout(combined)))
        overall_pred = torch.mean(torch.stack(overall_preds), dim=0)

        # ========== COMPUTE LOSS với Uncertainty Weighting ==========
        loss = None
        if labels is not None:
            loss_fct = nn.L1Loss()

            def avg_loss(preds_list, label):
                if label is None:
                    return torch.tensor(0.0, device=feature_vector.device)
                return sum(loss_fct(p.view(-1), label.view(-1)) for p in preds_list) / len(preds_list)

            # Task losses
            task_losses = [
                avg_loss(overall_preds, labels),      # Overall (main)
                avg_loss(tr_preds, label_tr),         # TR
                avg_loss(cc_preds, label_cc),         # CC
                avg_loss(lr_preds, label_lr),         # LR
                avg_loss(gra_preds, label_gra),       # GRA
            ]

            # Uncertainty weighting: precision * loss + log_var
            loss = 0
            for i, task_loss in enumerate(task_losses):
                if task_loss > 0:
                    precision = torch.exp(-self.log_vars[i])
                    loss += precision * task_loss + self.log_vars[i]

        return (loss, overall_pred) if loss is not None else overall_pred


# Alias để tương thích với code cũ
CustomDeberta = MultitaskDeberta


# =============================================================================
# CELL: THAY THẾ class CustomTrainer (khoảng dòng 1126 trong notebook)
# =============================================================================
"""
THAY THẾ HOÀN TOÀN class CustomTrainer:
"""

class MultitaskTrainer(Trainer):
    """
    Custom Trainer với:
    - Layer-wise Learning Rate Decay
    - Hỗ trợ Multitask heads
    """
    
    def create_optimizer(self):
        model = self.model
        no_decay = ["bias", "LayerNorm.weight"]

        lr = self.args.learning_rate
        wd = self.args.weight_decay
        layer_decay = 0.9  # Tỷ lệ giảm LR mỗi layer

        params = []
        n_layers = model.config.num_hidden_layers

        # Embeddings (LR thấp nhất)
        params.append({
            "params": [p for n, p in model.named_parameters()
                      if "embeddings" in n and not any(nd in n for nd in no_decay)],
            "weight_decay": wd,
            "lr": lr * (layer_decay ** (n_layers + 1)),
        })
        params.append({
            "params": [p for n, p in model.named_parameters()
                      if "embeddings" in n and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
            "lr": lr * (layer_decay ** (n_layers + 1)),
        })

        # Encoder layers (Layer càng cao -> LR càng lớn)
        for layer_i in range(n_layers):
            layer_name = f"encoder.layer.{layer_i}."

            params.append({
                "params": [p for n, p in model.named_parameters()
                          if layer_name in n and not any(nd in n for nd in no_decay)],
                "weight_decay": wd,
                "lr": lr * (layer_decay ** (n_layers - layer_i)),
            })
            params.append({
                "params": [p for n, p in model.named_parameters()
                          if layer_name in n and any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
                "lr": lr * (layer_decay ** (n_layers - layer_i)),
            })

        # Task heads (LR cao nhất)
        head_keywords = ["tr_head", "cc_head", "lr_head", "gra_head", 
                        "overall_head", "log_vars", "regressor"]
        params.append({
            "params": [p for n, p in model.named_parameters()
                      if any(h in n for h in head_keywords) and not any(nd in n for nd in no_decay)],
            "weight_decay": wd,
            "lr": lr,
        })
        params.append({
            "params": [p for n, p in model.named_parameters()
                      if any(h in n for h in head_keywords) and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
            "lr": lr,
        })

        self.optimizer = AdamW(
            params,
            lr=lr,
            eps=self.args.adam_epsilon,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
        )
        return self.optimizer


# Alias để tương thích với code cũ
CustomTrainer = MultitaskTrainer


# =============================================================================
# CELL: THAY THẾ DATA LOADING (khoảng dòng 936 trong notebook)
# Thay thế cell load tokenizer và df_train
# =============================================================================
"""
THAY THẾ cell load data để bao gồm component scores:
"""

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load với tất cả component scores cho Multitask
df_train = pd.read_csv(TRAIN_FILE)
df_train = df_train[["ID", "prompt", "image_description", "essay", "Overall", "TR", "CC", "LR", "GRA"]]

# Clean text
df_train['essay'] = df_train['essay'].apply(clean_text)
df_train['prompt'] = df_train['prompt'].apply(clean_text)
df_train['image_description'] = df_train['image_description'].apply(clean_text)

# Rename columns cho Multitask
df_train = df_train.rename(columns={
    "Overall": "label",        # Main label (giữ tương thích với Trainer)
    "TR": "label_tr",
    "CC": "label_cc",
    "LR": "label_lr",
    "GRA": "label_gra"
})

# Split train/val
train_df, val_df = train_test_split(
    df_train,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df_train['label'].astype(str)
)

print(f"Train: {len(train_df)}, Val: {len(val_df)}")
print(f"Columns: {df_train.columns.tolist()}")


# =============================================================================
# CELL: THAY THẾ tokenize_function (khoảng dòng 982 trong notebook)
# =============================================================================
"""
THAY THẾ tokenize_function:
"""

def tokenize_function(examples):
    sep = tokenizer.sep_token
    prompts = [str(p) if pd.notna(p) else "" for p in examples['prompt']]
    img_descs = [str(i) if pd.notna(i) else "" for i in examples["image_description"]]
    essays = [str(e) for e in examples['essay']]
    
    inputs = [f"{p} {sep} {d} {sep} {e}" for p, d, e in zip(prompts, img_descs, essays)]
    
    return tokenizer(
        inputs,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="do_not_pad"
    )


# =============================================================================
# CELL: THÊM MultitaskDataCollator (thêm cell mới sau data_collator)
# =============================================================================
"""
THÊM CELL MỚI - MultitaskDataCollator:
"""

class MultitaskDataCollator(DataCollatorWithPadding):
    """Data collator hỗ trợ multiple labels cho Multitask"""
    
    def __call__(self, features):
        # Tách labels ra trước
        label_keys = ['label', 'label_tr', 'label_cc', 'label_lr', 'label_gra']
        labels_dict = {key: [] for key in label_keys}

        for feature in features:
            for key in list(labels_dict.keys()):
                if key in feature:
                    labels_dict[key].append(feature.pop(key))

        # Gọi parent collator cho input features
        batch = super().__call__(features)

        # Thêm labels vào batch
        for key, values in labels_dict.items():
            if values and values[0] is not None:
                if key == 'label':
                    batch['labels'] = torch.tensor(values, dtype=torch.float)
                else:
                    batch[key] = torch.tensor(values, dtype=torch.float)

        return batch


# Sử dụng MultitaskDataCollator thay vì DataCollatorWithPadding
data_collator = MultitaskDataCollator(tokenizer=tokenizer)


# =============================================================================
# CELL: THAY THẾ TOKENIZATION (khoảng dòng 1076 trong notebook)
# =============================================================================
"""
THAY THẾ cell tokenization để remove đúng columns:
"""

print("Đang tokenize dữ liệu ...")
train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)

# Remove text columns (giữ lại label columns cho Multitask)
cols_to_remove = ['essay', 'prompt', 'image_description', 'ID']
cols_to_remove = [c for c in cols_to_remove if c in tokenized_train.column_names]
tokenized_train = tokenized_train.remove_columns(cols_to_remove)
tokenized_val = tokenized_val.remove_columns(cols_to_remove)

print(f"Train features: {tokenized_train.column_names}")


# =============================================================================
# CELL: THAY THẾ K-FOLD TRAINING (khoảng dòng 1432 trong notebook)
# =============================================================================
"""
THAY THẾ HOÀN TOÀN phần K-Fold training:
"""

def train_kfold_multitask():
    """
    K-Fold Cross-Validation với Multitask Learning
    """
    global df_train, tokenizer
    
    print("=" * 70)
    print(f"🚀 BẮT ĐẦU {N_FOLDS}-FOLD CROSS-VALIDATION VỚI MULTITASK LEARNING")
    print("=" * 70)
    
    # Load test data
    df_test = pd.read_csv(TEST_FILE)
    df_test['essay'] = df_test['essay'].apply(clean_text)
    df_test['prompt'] = df_test['prompt'].apply(clean_text)
    df_test['image_description'] = df_test['image_description'].apply(clean_text)
    
    # Tokenize test once
    test_dataset = Dataset.from_pandas(df_test.reset_index(drop=True))
    tokenized_test = test_dataset.map(tokenize_function, batched=True)
    test_ids = df_test['ID'].tolist()
    cols = ['essay', 'prompt', 'image_description', 'ID']
    cols = [c for c in cols if c in tokenized_test.column_names]
    tokenized_test = tokenized_test.remove_columns(cols)
    
    # Initialize
    oof_predictions = np.zeros(len(df_train))
    test_predictions = np.zeros(len(df_test))
    fold_maes = []
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    stratify_labels = df_train['label'].astype(str).values
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(df_train, stratify_labels)):
        print(f"\n{'='*70}")
        print(f"📂 FOLD {fold + 1}/{N_FOLDS}")
        print(f"{'='*70}")
        print(f"Train: {len(train_idx)}, Val: {len(val_idx)}")
        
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
        
        fold_dir = f"{save_dir_drive}/fold_{fold}"
        
        # Training args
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
        print(f"\n🏋️ Training Fold {fold + 1}...")
        trainer.train()
        
        # Save model
        trainer.save_model(f"{fold_dir}/best_model")
        
        # Evaluate
        eval_results = trainer.evaluate()
        fold_mae = eval_results['eval_mae']
        fold_maes.append(fold_mae)
        print(f"\n✅ Fold {fold + 1} MAE: {fold_mae:.4f}")
        
        # OOF predictions
        val_pred = trainer.predict(val_ds)
        val_preds = val_pred.predictions
        if isinstance(val_preds, tuple):
            val_preds = val_preds[0]
        oof_predictions[val_idx] = np.squeeze(val_preds)
        
        # Test predictions
        test_pred = trainer.predict(tokenized_test)
        test_preds = test_pred.predictions
        if isinstance(test_preds, tuple):
            test_preds = test_preds[0]
        test_predictions += np.squeeze(test_preds) / N_FOLDS
        
        # Cleanup
        del model, trainer
        gc.collect()
        torch.cuda.empty_cache()
    
    # ========== RESULTS ==========
    print("\n" + "=" * 70)
    print("📊 KẾT QUẢ K-FOLD CROSS-VALIDATION")
    print("=" * 70)
    
    for i, mae in enumerate(fold_maes):
        print(f"  Fold {i + 1}: MAE = {mae:.4f}")
    
    mean_mae = np.mean(fold_maes)
    std_mae = np.std(fold_maes)
    print(f"\n  📈 Mean MAE: {mean_mae:.4f} ± {std_mae:.4f}")
    
    # OOF MAE
    oof_processed = post_process_score(oof_predictions)
    oof_mae = mean_absolute_error(df_train['label'].values, oof_processed)
    print(f"  📊 OOF MAE (post-processed): {oof_mae:.4f}")
    
    # Create submission
    test_processed = post_process_score(test_predictions)
    submission = pd.DataFrame({
        'ID': test_ids,
        'Overall': test_processed
    })
    submission.to_csv("submission_multitask_kfold.csv", index=False)
    print(f"\n💾 Submission saved to submission_multitask_kfold.csv")
    print(submission.head(10))
    
    return oof_predictions, test_predictions, fold_maes


# =============================================================================
# CELL: CHẠY TRAINING
# =============================================================================
"""
THÊM CELL ĐỂ CHẠY K-FOLD TRAINING:
"""

# Chạy K-Fold Multitask Training
oof_preds, test_preds, fold_maes = train_kfold_multitask()

print(f"\n🎉 HOÀN TẤT! Mean MAE: {np.mean(fold_maes):.4f}")
print(f"📁 File submission: submission_multitask_kfold.csv")
