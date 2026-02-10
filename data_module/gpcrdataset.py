from torch.utils.data import Dataset
import pandas as pd
import torch
import lmdb
import pickle


class GPCRDataset(Dataset):
	def __init__(self, data_path, tokenizer_mol, max_len_mol=300):
		self.df = pd.read_csv(data_path)
		self.tokenizer_mol = tokenizer_mol
		self.max_len_mol = max_len_mol
		self.load_cache()

	def load_cache(self):
		self.prot_cache = {}
		env = lmdb.open('data/esm2_feat', map_size=(1024**3), readonly=True, lock=False)
		with env.begin() as txn:
			for uniprotid in self.df['uniprotid'].unique():
				key = str(uniprotid).encode('utf-8')
				value = txn.get(key)
				if value is not None:
					self.prot_cache[uniprotid] = pickle.loads(value)
				else:
					print(f"Feature not found for {uniprotid}")
		env.close()

	def __len__(self):
		return len(self.df)
	
	def __getitem__(self, idx):
		row = self.df.iloc[idx]
		uniprotid = row['uniprotid']
		mol_enc = self.tokenizer_mol(
			row['canonical_smiles'],
			padding='max_length',
			truncation=True,
			max_length=self.max_len_mol,
			return_tensors='pt'
		)
		prot_emb = self.prot_cache.get(uniprotid, None)
		mechanism = 1 if row['activity_type'] == 'Agonist' else 0

		return {
			'input_ids_mol': mol_enc['input_ids'].squeeze(0),
			'attention_mask_mol': mol_enc['attention_mask'].squeeze(0),
			'input_prot': prot_emb['last_hidden_state'],
			'attention_mask_prot': prot_emb['attention_mask'],
			'label': torch.tensor(row['p_value'], dtype=torch.float),
			'mechanism': torch.tensor(mechanism, dtype=torch.long)
		}
	