import pandas as pd
import torch

from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm


class GPCRDataset(Dataset):
	def __init__(self, prot_seqs):
		self.df = prot_seqs
		self.tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
		self.max_len_prot = 512

	def __len__(self):
		return len(self.df)
	
	def __getitem__(self, idx):
		row = self.df.iloc[idx]
		prot_enc = self.tokenizer(
			row['prot_seq'],
			padding='max_length',
			truncation=True,
			max_length=self.max_len_prot,
			return_tensors='pt'
		)
		return {
			'uniprotid': row['uniprotid'],
			'input_ids_prot': prot_enc['input_ids'].squeeze(0),
			'attention_mask_prot': prot_enc['attention_mask'].squeeze(0),
		}

prot_encoder = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D").cuda()
prot_seqs = {}
for path in ['data/glass_gpcr_curated_dataset.csv', 'data/aigpro/ours_external_test.csv', 'data/aigpro/ours_independent_test.csv']:
	df = pd.read_csv(path)
	df = df[['prot_seq', 'uniprotid']].drop_duplicates()
	for _, row in df.iterrows():
		if row['uniprotid'] not in prot_seqs:
			prot_seqs[row['uniprotid']] = row['prot_seq']
prot_seqs_df = pd.DataFrame(list(prot_seqs.items()), columns=['uniprotid', 'prot_seq'])
prot_dataset = GPCRDataset(prot_seqs_df)
batch_size = 128
dataloader = torch.utils.data.DataLoader(prot_dataset, shuffle=False, batch_size=batch_size)
import lmdb
import pickle
lmdb_path = 'data/esm2_feat'
env = lmdb.open(lmdb_path, map_size=(1024**3), readonly=False, lock=False)
with env.begin(write=True) as txn:
	for i, batch in enumerate(dataloader):
		with torch.no_grad():
			outputs = prot_encoder(
				input_ids=batch['input_ids_prot'].cuda(),
				attention_mask=batch['attention_mask_prot'].cuda()
			)
		
			for j in tqdm(range(len(batch['uniprotid']))):
				res = {
					'last_hidden_state': outputs.last_hidden_state[j].cpu(),
					'attention_mask': batch['attention_mask_prot'][j].cpu()
				}
				key = batch['uniprotid'][j].encode('utf-8')
				value = pickle.dumps(res)
				txn.put(key, value)
env.close()
