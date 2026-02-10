from transformers import PreTrainedModel, AutoModelForMaskedLM, PretrainedConfig
import torch.nn as nn
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from utils import get_metrics, masked_avg_pool1d
from transformers import Trainer
import numpy as np
from torch.utils.data import DataLoader, WeightedRandomSampler


class DSQGPCRConfig(PretrainedConfig):
	def __init__(self, mol_model="DeepChem/MoLFormer-c3-1.1B", hidden_dim=256, loss_reg_weight=1.0, loss_rank_weight=1.0, loss_ortho_weight=1.0, loss_gate_weight=1.0, mwc_gate=False, **kwargs):
		super().__init__(**kwargs)
		self.mol_model = mol_model
		self.hidden_dim = hidden_dim
		self.loss_reg_weight = loss_reg_weight
		self.loss_rank_weight = loss_rank_weight
		self.loss_ortho_weight = loss_ortho_weight
		self.loss_gate_weight = loss_gate_weight
		self.mwc_gate = mwc_gate


class MWCGate(nn.Module):
	def __init__(self, hidden_dim):
		super().__init__()
		self.conf_energy_proj = nn.Linear(hidden_dim, 1)
		self.tau = nn.Parameter(torch.tensor(1.0))
	
	def forward(self, pred_active, pred_inactive, prot_cls):
		delta_e_conf = self.conf_energy_proj(prot_cls)
		tau = F.softplus(self.tau)
		p_active_logits = ((pred_active - pred_inactive) - delta_e_conf) / tau
		return p_active_logits
	

class DSQGPCRModel(PreTrainedModel):
	config_class = DSQGPCRConfig

	def __init__(self, config):
		super().__init__(config)			
		self.mol_encoder = AutoModelForMaskedLM.from_pretrained(config.mol_model, trust_remote_code=True, deterministic_eval=True)

		mol_dim = self.mol_encoder.config.hidden_size
		prot_dim = 1280  # fixed dimension for ESM2_t33_650M_UR50D

		self.mol_proj = nn.Linear(mol_dim, config.hidden_dim)
		self.prot_proj = nn.Linear(prot_dim, config.hidden_dim)

		self.num_queries = 16
		self.active_query = nn.Parameter(torch.randn(1, self.num_queries, config.hidden_dim))
		self.inactive_query = nn.Parameter(torch.randn(1, self.num_queries, config.hidden_dim))

		self.state_cross_attn = nn.MultiheadAttention(embed_dim=config.hidden_dim, num_heads=8, batch_first=True)
		self.inter_cross_attn = nn.MultiheadAttention(embed_dim=config.hidden_dim, num_heads=8, batch_first=True)
		self.mwc_gate = getattr(config, 'mwc_gate', False)
		if self.mwc_gate:
			self.gate_net = MWCGate(config.hidden_dim)
		else:
			self.gate_net = nn.Sequential(
				nn.Linear(config.hidden_dim * 3, config.hidden_dim),
				nn.BatchNorm1d(config.hidden_dim),
				nn.GELU(),
				nn.Linear(config.hidden_dim, 1),
			)
		self.head_active = nn.Sequential(
			nn.Linear(config.hidden_dim, config.hidden_dim),
			nn.BatchNorm1d(config.hidden_dim),
			nn.GELU(),
			nn.Dropout(0.1),
			nn.Linear(config.hidden_dim, config.hidden_dim//2),
			nn.GELU(),
			nn.Linear(config.hidden_dim//2, 1)
		)
		self.head_inactive = nn.Sequential(
			nn.Linear(config.hidden_dim, config.hidden_dim),
			nn.BatchNorm1d(config.hidden_dim),
			nn.GELU(),
			nn.Dropout(0.1),
			nn.Linear(config.hidden_dim, config.hidden_dim//2),
			nn.GELU(),
			nn.Linear(config.hidden_dim//2, 1)
		)
		self.freeze()

	def freeze(self):
		for param in self.mol_encoder.parameters():
			param.requires_grad = False

	def forward(self, input_ids_mol, attention_mask_mol, input_prot, attention_mask_prot, labels=None, mechanism=None):
		batch_size = input_prot.size(0)
		with torch.no_grad():
			h_l_raw = self.mol_encoder.molformer(input_ids=input_ids_mol, attention_mask=attention_mask_mol)[0]
		h_p = self.prot_proj(input_prot).contiguous()
		h_l = self.mol_proj(h_l_raw)
		h_l_pool = masked_avg_pool1d(h_l, attention_mask_mol)

		q_active = self.active_query.expand(batch_size, -1, -1).contiguous()
		q_inactive = self.inactive_query.expand(batch_size, -1, -1).contiguous()

		z_active, _ = self.state_cross_attn(query=q_active, key=h_p, value=h_p, key_padding_mask=~attention_mask_prot.bool())
		z_inactive, _ = self.state_cross_attn(query=q_inactive, key=h_p, value=h_p, key_padding_mask=~attention_mask_prot.bool())

		e_active, _ = self.inter_cross_attn(query=h_l, key=z_active, value=z_active)
		e_active_pool = masked_avg_pool1d(e_active, attention_mask_mol)

		e_inactive, _ = self.inter_cross_attn(query=h_l, key=z_inactive, value=z_inactive)
		e_inactive_pool = masked_avg_pool1d(e_inactive, attention_mask_mol)

		pred_active = self.head_active(e_active_pool)
		pred_inactive = self.head_inactive(e_inactive_pool)
		prot_cls = masked_avg_pool1d(h_p, attention_mask_prot)
		if self.mwc_gate:
			p_active_logits = self.gate_net(pred_active, pred_inactive, prot_cls)
		else:
			p_active_logits = self.gate_net(torch.cat([h_l_pool, z_active.mean(dim=1), z_inactive.mean(dim=1)], dim=1))
		p_active_prob = torch.sigmoid(p_active_logits)
		
		pred_final = p_active_prob * pred_active + (1 - p_active_prob) * pred_inactive
		
		loss = None
		if labels is not None and mechanism is not None:
			loss, loss_reg, loss_gate, loss_ortho, loss_rank = self.compute_physics_loss(pred_final, p_active_logits, pred_active, pred_inactive, z_active, z_inactive, labels, mechanism)
		return {"loss": loss, "pred_final": pred_final, "p_active_prob": p_active_prob, "mechanism": mechanism, "loss_reg": loss_reg, "loss_gate": loss_gate, "loss_ortho": loss_ortho, "loss_rank": loss_rank}
		
	def compute_physics_loss(self, pred_final, p_active_logits, pred_active, pred_inactive, z_active, z_inactive, targets, task_labels):
		
		loss_reg = self.config.loss_reg_weight * nn.MSELoss()(pred_final.squeeze(), targets)
		loss_gate = self.config.loss_gate_weight * nn.BCEWithLogitsLoss()(p_active_logits.squeeze(), task_labels.float())

		loss_ortho = self.config.loss_ortho_weight * torch.mean(torch.abs(F.cosine_similarity(z_active, z_inactive, dim=1)))

		rank_targets = (task_labels * 2) - 1
		margin_loss = nn.MarginRankingLoss(margin=1.0)

		loss_rank = self.config.loss_rank_weight * margin_loss(pred_active.squeeze(), pred_inactive.squeeze(), rank_targets.float())
		total_loss = loss_reg + loss_gate + loss_ortho + loss_rank
		return total_loss, loss_reg, loss_gate, loss_ortho, loss_rank

def compute_metrics(eval_pred):
	predictions = eval_pred.predictions
	labels = eval_pred.label_ids  # (N,)
	y_pred = predictions[0].squeeze()
	p_active_prob = predictions[1].squeeze()
	mechanism = predictions[2].squeeze()

	metrics = get_metrics(labels, y_pred, "overall")

	mask_active = (mechanism == 1)
	mask_inactive = (mechanism == 0)

	metrics.update(get_metrics(labels[mask_active], y_pred[mask_active], "active"))
	metrics.update(get_metrics(labels[mask_inactive], y_pred[mask_inactive], "inactive"))
	gate_preds = (p_active_prob > 0.5).astype(float)
	router_acc = accuracy_score(mechanism, gate_preds)
	metrics['router_acc'] = router_acc
	return metrics


class DSQGPCRTrainer(Trainer):
	def get_train_dataloader(self):
		if self.train_dataset is None:
			raise ValueError("Trainer: training requires a train_dataset.")
		train_dataset = self.train_dataset
		mechanisms = train_dataset.df['activity_type'].apply(lambda x: 1 if x == 'Agonist' else 0).values
		class_counts = np.bincount(mechanisms)
		class_weights = 1.0 / class_counts
		sample_weights = class_weights[mechanisms]
		sampler = WeightedRandomSampler(
			weights=sample_weights,
			num_samples=len(sample_weights),
			replacement=True
		)
		return DataLoader(
			train_dataset,
			batch_size=self.args.train_batch_size,
			sampler=sampler,
			collate_fn=self.data_collator,
			drop_last=self.args.dataloader_drop_last,
			num_workers=self.args.dataloader_num_workers,
			pin_memory=self.args.dataloader_pin_memory,
		)
	def compute_loss(self, model, inputs, return_outputs=False):
		labels = inputs.get('labels')
		mechanism = inputs.get("mechanism")

		outputs = model(
			input_ids_mol=inputs['input_ids_mol'],
			attention_mask_mol=inputs['attention_mask_mol'],
			input_prot=inputs['input_prot'],
			attention_mask_prot=inputs['attention_mask_prot'],
			labels=labels,
			mechanism=mechanism
		)
		loss = outputs['loss']
		self.individual_loss_dict = {
			'loss_step': loss.item(),
			'loss_reg': outputs['loss_reg'].item(),
			'loss_gate': outputs['loss_gate'].item(),
			'loss_ortho': outputs['loss_ortho'].item(),
			'loss_rank': outputs['loss_rank'].item(),
		}
		return (loss, outputs) if return_outputs else loss

	def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
		if hasattr(self, 'individual_loss_dict'):
			logs_to_sync = self.individual_loss_dict.copy()		
			prefix = 'train' if self.model.training else 'eval'
			logs.update({f"{prefix}_{k}": v for k, v in logs_to_sync.items()})
		super().log(logs)