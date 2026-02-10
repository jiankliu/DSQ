import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
import torch
import torch.nn.functional as F

def get_cindex(Y, P):
	P = P[:,np.newaxis] - P
	P = np.float32(P==0) * 0.5 + np.float32(P>0)

	Y = Y[:,np.newaxis] - Y
	Y = np.tril(np.float32(Y>0), 0)

	P_sum = np.sum(P*Y)
	Y_sum = np.sum(Y)

	if Y_sum==0:
		return 0
	else:
		return P_sum/Y_sum

def get_metrics(true, pred, prefix):
	mse = mean_squared_error(true, pred)
	rmse = np.sqrt(mse)
	mae = mean_absolute_error(true, pred)
	r2 = r2_score(true, pred)
	pcc = pearsonr(true, pred)[0]
	scc = spearmanr(true, pred)[0]
	cindex = get_cindex(true, pred)
	metrics = {
		f"{prefix}_mse": mse,
		f"{prefix}_mae": mae,
		f"{prefix}_rmse": rmse,
		f"{prefix}_r2": r2,
		f"{prefix}_cindex": cindex,
		f"{prefix}_pcc": pcc,
		f"{prefix}_scc": scc
	}
	return metrics

def masked_avg_pool1d(hidden_states, attention_mask, eps=1e-9):
	attention_mask = attention_mask.unsqueeze(-1).expand_as(hidden_states).float()
	sum_embeddings = torch.sum(hidden_states * attention_mask, dim=1)
	sum_mask = torch.clamp(attention_mask.sum(dim=1), min=eps)
	embedding = sum_embeddings / sum_mask
	return embedding