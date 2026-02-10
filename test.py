
import sys
from pathlib import Path
script_dir = str(Path(__file__).resolve().parent)
if script_dir not in sys.path:
    sys.path.append(script_dir)

import torch
from transformers import AutoTokenizer
import numpy as np
from transformers import Trainer, TrainingArguments
import os
import random
from models.dsqgpcr import DSQGPCRModel, DSQGPCRTrainer, DSQGPCRConfig
from data_module.gpcrdataset import GPCRDataset
from models.dsqgpcr import compute_metrics
import argparse

def main(args):
	mol_tokenizer = AutoTokenizer.from_pretrained("DeepChem/MoLFormer-c3-1.1B", trust_remote_code=True)

	test_dataset = GPCRDataset(
		data_path=args.test_data_path,
		tokenizer_mol=mol_tokenizer,
	)
	config = DSQGPCRConfig(
		hidden_dim=args.hidden_dim,
		mwc_gate=args.mwc_gate,
	)
	model = DSQGPCRModel(config)
	
	sd = torch.load(os.path.join(args.ckpt, 'pytorch_model.bin'), map_location='cpu')
	missing, unexpect = model.load_state_dict(sd)
	print(f"Missing keys: {missing}")
	print(f"Unexpected keys: {unexpect}")

	training_args = TrainingArguments(
		output_dir=args.ckpt,
		per_device_eval_batch_size=args.batch_size,
		fp16=(args.use_amp == 'fp16'),
		bf16=(args.use_amp == 'bf16'),
		remove_unused_columns=False,
		report_to="none"
	)
	trainer = DSQGPCRTrainer(
		model=model,
		args=training_args,
	)
	preds = trainer.predict(test_dataset)

	if trainer.is_world_process_zero():
		metrics = compute_metrics(preds)
		[print(f"{key}: {value}") for key, value in metrics.items()]
		with open(os.path.join(args.ckpt, f'test_metrics.txt'), 'w') as f:
			print(f'Overall test result: MSE {metrics["overall_mse"]} RMSE {metrics["overall_rmse"]} MAE {metrics["overall_mae"]} R2 {metrics["overall_r2"]} PCC {metrics["overall_pcc"]} SCC {metrics["overall_scc"]} C-index {metrics["overall_cindex"]}', file=f)
			print(f'Active test result: MSE {metrics["active_mse"]} RMSE {metrics["active_rmse"]} MAE {metrics["active_mae"]} R2 {metrics["active_r2"]} PCC {metrics["active_pcc"]} SCC {metrics["active_scc"]} C-index {metrics["active_cindex"]}', file=f)
			print(f'Inactive test result: MSE {metrics["inactive_mse"]} RMSE {metrics["inactive_rmse"]} MAE {metrics["inactive_mae"]} R2 {metrics["inactive_r2"]} PCC {metrics["inactive_pcc"]} SCC {metrics["inactive_scc"]} C-index {metrics["inactive_cindex"]}', file=f)
if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument('--model', type=str, default='dsqgpcr', help='Model name or path')
	parser.add_argument('--ckpt', type=str, required=True, help='Path to model checkpoint directory')
	parser.add_argument('--batch_size', type=int, default=384, help='Batch size for training and evaluation')
	parser.add_argument('--test_data_path', type=str, default='data/test.csv', help='Path to test dataset CSV file')
	parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden dimension size for projection layers')
	parser.add_argument('--use_amp', type=str, default='bf16', choices=['no', 'fp16', 'bf16'], help='Use automatic mixed precision training (fp16 or bf16)')
	parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
	parser.add_argument('--mwc_gate', action='store_true', help='Use MWC gating mechanism')
	args = parser.parse_args()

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