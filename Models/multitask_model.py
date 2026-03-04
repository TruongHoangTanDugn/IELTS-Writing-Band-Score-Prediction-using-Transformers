"""
Multitask Learning Model for IELTS Writing Score Prediction
============================================================
This module contains the MultitaskDeberta model that predicts:
- Overall score (main task)
- TR (Task Response) score
- CC (Coherence and Cohesion) score  
- LR (Lexical Resource) score
- GRA (Grammatical Range and Accuracy) score
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DebertaV2PreTrainedModel, DebertaV2Model


class MultitaskDeberta(DebertaV2PreTrainedModel):
    """
    DeBERTa model với Multitask Learning heads cho IELTS score prediction.
    
    Architecture:
    - Shared DeBERTa backbone
    - Mean + Max pooling từ hidden states
    - 4 task-specific heads cho component scores (TR, CC, LR, GRA)
    - 1 overall head kết hợp features + component predictions
    - Multi-sample dropout cho regularization
    """
    
    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        
        # Hidden size sau khi concat mean + max pooling
        hidden_size = config.hidden_size * 2
        
        # Multi-sample Dropout (5 dropout layers với tỷ lệ khác nhau)
        self.dropouts = nn.ModuleList([nn.Dropout(0.1 * (i + 1)) for i in range(5)])
        
        # ========== Task-specific heads cho component scores ==========
        # Mỗi head dự đoán 1 điểm thành phần
        self.tr_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        
        self.cc_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        
        self.lr_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        
        self.gra_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        
        # ========== Overall head ==========
        # Kết hợp pooled features + 4 component predictions
        # Input: hidden_size (pooled) + 4 (component scores)
        self.overall_head = nn.Sequential(
            nn.Linear(hidden_size + 4, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1)
        )
        
        # ========== Learnable task weights (Uncertainty Weighting) ==========
        # log_var cho mỗi task: overall, tr, cc, lr, gra
        self.log_vars = nn.Parameter(torch.zeros(5))
        
        self.init_weights()
    
    def feature(self, input_ids, attention_mask):
        """
        Extract features từ DeBERTa encoder với Mean + Max pooling.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            pooled_features: [batch_size, hidden_size * 2]
        """
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state  # [batch, seq_len, hidden_size]
        
        # Mean Pooling
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = input_mask_expanded.sum(1)
        sum_mask = torch.clamp(sum_mask, min=1e-9)
        mean_embeddings = sum_embeddings / sum_mask
        
        # Max Pooling
        hidden_states_for_max = last_hidden_state.clone()
        hidden_states_for_max[input_mask_expanded == 0] = -1e9
        max_embeddings = torch.max(hidden_states_for_max, 1)[0]
        
        # Concat Mean + Max
        return torch.cat([mean_embeddings, max_embeddings], dim=1)
    
    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,           # Overall label
        label_tr=None,         # TR component label
        label_cc=None,         # CC component label
        label_lr=None,         # LR component label
        label_gra=None,        # GRA component label
        **kwargs
    ):
        """
        Forward pass với multitask predictions.
        
        Returns:
            Nếu labels được cung cấp: (loss, logits_dict)
            Nếu không: logits_dict
        """
        # Extract features
        feature_vector = self.feature(input_ids, attention_mask)
        
        # ========== Multi-sample dropout cho component predictions ==========
        tr_preds = []
        cc_preds = []
        lr_preds = []
        gra_preds = []
        
        for dropout in self.dropouts:
            dropped = dropout(feature_vector)
            tr_preds.append(self.tr_head(dropped))
            cc_preds.append(self.cc_head(dropped))
            lr_preds.append(self.lr_head(dropped))
            gra_preds.append(self.gra_head(dropped))
        
        # Average predictions từ multiple dropouts
        tr_pred = torch.mean(torch.stack(tr_preds), dim=0)
        cc_pred = torch.mean(torch.stack(cc_preds), dim=0)
        lr_pred = torch.mean(torch.stack(lr_preds), dim=0)
        gra_pred = torch.mean(torch.stack(gra_preds), dim=0)
        
        # ========== Overall prediction ==========
        # Kết hợp pooled features + component predictions
        combined_features = torch.cat([
            feature_vector,
            tr_pred.detach(),  # Detach để tránh gradient flow ngược
            cc_pred.detach(),
            lr_pred.detach(),
            gra_pred.detach()
        ], dim=1)
        
        # Multi-sample dropout cho overall head
        overall_preds = []
        for dropout in self.dropouts:
            overall_preds.append(self.overall_head(dropout(combined_features)))
        overall_pred = torch.mean(torch.stack(overall_preds), dim=0)
        
        # Dict chứa tất cả predictions
        logits = {
            'overall': overall_pred,
            'tr': tr_pred,
            'cc': cc_pred,
            'lr': lr_pred,
            'gra': gra_pred
        }
        
        # ========== Compute loss nếu có labels ==========
        loss = None
        if labels is not None:
            loss = self._compute_multitask_loss(
                logits,
                labels, label_tr, label_cc, label_lr, label_gra,
                tr_preds, cc_preds, lr_preds, gra_preds, overall_preds
            )
        
        if loss is not None:
            return (loss, overall_pred)  # Return overall pred cho compatibility với Trainer
        return overall_pred
    
    def _compute_multitask_loss(
        self,
        logits,
        label_overall, label_tr, label_cc, label_lr, label_gra,
        tr_preds_list, cc_preds_list, lr_preds_list, gra_preds_list, overall_preds_list
    ):
        """
        Compute multitask loss với uncertainty weighting.
        
        Uncertainty weighting: loss_i = exp(-log_var_i) * L_i + log_var_i
        Điều này cho phép model tự động học weights cho mỗi task.
        """
        loss_fct = nn.L1Loss()
        losses = []
        
        # Helper function để compute loss với multi-sample dropout
        def compute_task_loss(preds_list, label):
            if label is None:
                return torch.tensor(0.0, device=self.device)
            task_loss = 0
            for pred in preds_list:
                task_loss += loss_fct(pred.view(-1), label.view(-1))
            return task_loss / len(preds_list)
        
        # Compute loss cho mỗi task
        task_losses = [
            compute_task_loss(overall_preds_list, label_overall),  # Overall
            compute_task_loss(tr_preds_list, label_tr),            # TR
            compute_task_loss(cc_preds_list, label_cc),            # CC
            compute_task_loss(lr_preds_list, label_lr),            # LR
            compute_task_loss(gra_preds_list, label_gra),          # GRA
        ]
        
        # Apply uncertainty weighting
        total_loss = 0
        for i, task_loss in enumerate(task_losses):
            if task_loss > 0:
                # Uncertainty weighting formula
                precision = torch.exp(-self.log_vars[i])
                weighted_loss = precision * task_loss + self.log_vars[i]
                total_loss += weighted_loss
        
        return total_loss


class MultitaskDebertaSimple(DebertaV2PreTrainedModel):
    """
    Phiên bản đơn giản hơn cho debugging và baseline comparison.
    Sử dụng static weights thay vì uncertainty weighting.
    """
    
    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        
        hidden_size = config.hidden_size * 2
        self.dropouts = nn.ModuleList([nn.Dropout(0.1 * (i + 1)) for i in range(5)])
        
        # Simple linear heads
        self.tr_head = nn.Linear(hidden_size, 1)
        self.cc_head = nn.Linear(hidden_size, 1)
        self.lr_head = nn.Linear(hidden_size, 1)
        self.gra_head = nn.Linear(hidden_size, 1)
        
        # Overall = weighted sum of components + learned residual
        self.overall_residual = nn.Linear(hidden_size, 1)
        
        # Static weights for loss
        self.loss_weights = {
            'overall': 1.0,
            'tr': 0.25,
            'cc': 0.25,
            'lr': 0.25,
            'gra': 0.25
        }
        
        self.init_weights()
    
    def feature(self, input_ids, attention_mask):
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        mean_embeddings = sum_embeddings / sum_mask
        
        hidden_states_for_max = last_hidden_state.clone()
        hidden_states_for_max[input_mask_expanded == 0] = -1e9
        max_embeddings = torch.max(hidden_states_for_max, 1)[0]
        
        return torch.cat([mean_embeddings, max_embeddings], dim=1)
    
    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        label_tr=None,
        label_cc=None,
        label_lr=None,
        label_gra=None,
        **kwargs
    ):
        feature_vector = self.feature(input_ids, attention_mask)
        
        # Multi-sample dropout predictions
        tr_preds, cc_preds, lr_preds, gra_preds, residual_preds = [], [], [], [], []
        
        for dropout in self.dropouts:
            dropped = dropout(feature_vector)
            tr_preds.append(self.tr_head(dropped))
            cc_preds.append(self.cc_head(dropped))
            lr_preds.append(self.lr_head(dropped))
            gra_preds.append(self.gra_head(dropped))
            residual_preds.append(self.overall_residual(dropped))
        
        tr_pred = torch.mean(torch.stack(tr_preds), dim=0)
        cc_pred = torch.mean(torch.stack(cc_preds), dim=0)
        lr_pred = torch.mean(torch.stack(lr_preds), dim=0)
        gra_pred = torch.mean(torch.stack(gra_preds), dim=0)
        residual_pred = torch.mean(torch.stack(residual_preds), dim=0)
        
        # Overall = average of components + residual
        overall_pred = (tr_pred + cc_pred + lr_pred + gra_pred) / 4 + residual_pred
        
        loss = None
        if labels is not None:
            loss_fct = nn.L1Loss()
            
            def avg_loss(preds_list, label):
                if label is None:
                    return 0
                return sum(loss_fct(p.view(-1), label.view(-1)) for p in preds_list) / len(preds_list)
            
            loss = (
                self.loss_weights['overall'] * avg_loss(
                    [(tp + cp + lp + gp) / 4 + rp for tp, cp, lp, gp, rp 
                     in zip(tr_preds, cc_preds, lr_preds, gra_preds, residual_preds)],
                    labels
                ) +
                self.loss_weights['tr'] * avg_loss(tr_preds, label_tr) +
                self.loss_weights['cc'] * avg_loss(cc_preds, label_cc) +
                self.loss_weights['lr'] * avg_loss(lr_preds, label_lr) +
                self.loss_weights['gra'] * avg_loss(gra_preds, label_gra)
            )
        
        if loss is not None:
            return (loss, overall_pred)
        return overall_pred
