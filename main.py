import sys
from pathlib import Path
script_dir = str(Path(__file__).resolve().parent)
if script_dir not in sys.path:
    sys.path.append(script_dir)

import torch
from transformers import AutoTokenizer
import numpy as np
from transformers import EarlyStoppingCallback, TrainerCallback
from transformers import Trainer, TrainingArguments
import os
import random
from models.dsqgpcr import DSQGPCRModel, DSQGPCRTrainer, DSQGPCRConfig
from data_module.gpcrdataset import GPCRDataset
from models.dsqgpcr import compute_metrics
import argparse


class StepTrackerCallback(TrainerCallback):
	def on_step_begin(self, args, state, control, model=None, **kwargs):
		if hasattr(model, 'module'):
			model.module.current_step = state.global_step
		else:
			model.current_step = state.global_step

def main(args):
	mol_tokenizer = AutoTokenizer.from_pretrained("DeepChem/MoLFormer-c3-1.1B", trust_remote_code=True)

	train_dataset = GPCRDataset(
		data_path=args.train_data_path,
		tokenizer_mol=mol_tokenizer,
	)
	val_dataset = GPCRDataset(
		data_path=args.val_data_path,
		tokenizer_mol=mol_tokenizer,
	)
	config = DSQGPCRConfig(
		hidden_dim=args.hidden_dim,
		loss_reg_weight=args.loss_reg_weight,
		loss_rank_weight=args.loss_rank_weight,
		loss_ortho_weight=args.loss_ortho_weight,
		loss_gate_weight=args.loss_gate_weight,
		mwc_gate=args.mwc_gate,
	)
	model = DSQGPCRModel(config)

	training_args = TrainingArguments(
		output_dir=args.output_dir,
		num_train_epochs=args.num_epochs,
		per_device_train_batch_size=args.batch_size,
		per_device_eval_batch_size=args.batch_size,
		evaluation_strategy="epoch",
		save_strategy="epoch",
		logging_dir="./logs",
		logging_steps=args.logging_steps,
		learning_rate=args.learning_rate,
		remove_unused_columns=False,
		load_best_model_at_end=True,
		metric_for_best_model="eval_loss",
		greater_is_better=False,
		report_to="wandb",
		ddp_find_unused_parameters=True,
		fp16=(args.use_amp == 'fp16'),
		bf16=(args.use_amp == 'bf16'),
		save_safetensors=False,
		eval_accumulation_steps=10,
	)

	trainer = DSQGPCRTrainer(
		model=model,
		args=training_args,
		train_dataset=train_dataset,
		eval_dataset=val_dataset,
		compute_metrics=compute_metrics,
		callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience), StepTrackerCallback()]
	)
	total_params = sum(p.numel() for p in trainer.model.parameters())
	trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
	print(f'Total parameters: {total_params}, Trainable parameters: {trainable_params}')
	
	trainer.train()

if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument('--model', type=str, default='dsqgpcr', help='Model name or path')
	parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training and evaluation')
	parser.add_argument('--num_epochs', type=int, default=100, help='Number of training epochs')
	parser.add_argument('--learning_rate', type=float, default=5e-4, help='Learning rate for optimizer')
	parser.add_argument('--output_dir', type=str, default='./results', help='Directory to save training outputs and logs')
	parser.add_argument('--run_name', type=str, default='debug', help='WandB run name'
	)
	parser.add_argument('--train_data_path', type=str, default='data/train.csv', help='Path to training dataset CSV file')
	parser.add_argument('--val_data_path', type=str, default='data/val.csv', help='Path to validation dataset CSV file')
	parser.add_argument('--logging_steps', type=int, default=10, help='Number of steps between logging')
	parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden dimension size for projection layers')
	parser.add_argument('--loss_reg_weight', type=float, default=1.0, help='Weight for regression loss component')
	parser.add_argument('--loss_rank_weight', type=float, default=0.5, help='Weight for ranking loss component')
	parser.add_argument('--loss_ortho_weight', type=float, default=0.5, help='Weight for orthogonality loss component')
	parser.add_argument('--loss_gate_weight', type=float, default=0.5, help='Weight for gating loss component')
	parser.add_argument('--use_amp', type=str, default='bf16', choices=['no', 'fp16', 'bf16'], help='Use automatic mixed precision training (fp16 or bf16)')
	parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
	parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
	parser.add_argument('--mwc_gate', action='store_true', help='Use MWC gating mechanism')
	args = parser.parse_args()

	os.environ["WANDB_PROJECT"] = "DSQ-GPCR"
	os.environ['WANDB_NAME'] = args.run_name
	os.environ['TOKENIZERS_PARALLELISM'] = 'false'

	def seed_everything(seed=42):
		random.seed(seed)
		np.random.seed(seed)
		torch.manual_seed(seed)
		if torch.cuda.is_available():
			torch.cuda.manual_seed_all(seed)
		torch.backends.cudnn.deterministic = True

	seed_everything(args.seed)

	main(args)