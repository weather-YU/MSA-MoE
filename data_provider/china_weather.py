import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

class ChinaWeatherDataset(Dataset):
    def __init__(self, data_path, flag='train', seq_len=96, pred_len=24, scale=True):
        assert flag in ['train', 'val', 'test']
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.scale = scale
        self.flag = flag
        self._load(data_path)

    def _load(self, path):
        df = pd.read_csv(path)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        cols = ['temp_max','temp_min','temp_mean',
                'windspeed_max','windgusts_max',
                'precip','sunshine_duration','OT']
        data = df[cols].values.astype(np.float32)
        n = len(data)
        borders = {
            'train': [0,         int(n*0.7)],
            'val':   [int(n*0.7),int(n*0.8)],
            'test':  [int(n*0.8),n]
        }
        b = borders[self.flag]
        if self.scale:
            self.scaler = StandardScaler()
            self.scaler.fit(data[:int(n*0.7)])
            data = self.scaler.transform(data)
        self.data = data[b[0]:b[1]]
        self.target_idx = cols.index('OT')

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        x = self.data[idx:idx+self.seq_len]
        y = self.data[idx+self.seq_len:idx+self.seq_len+self.pred_len, self.target_idx]
        return torch.tensor(x), torch.tensor(y)

def get_dataloaders(path, seq_len=96, pred_len=24, batch_size=32):
    train = ChinaWeatherDataset(path, 'train', seq_len, pred_len)
    val   = ChinaWeatherDataset(path, 'val',   seq_len, pred_len)
    test  = ChinaWeatherDataset(path, 'test',  seq_len, pred_len)
    return (DataLoader(train, batch_size=batch_size, shuffle=True,  drop_last=True),
            DataLoader(val,   batch_size=batch_size, shuffle=False),
            DataLoader(test,  batch_size=batch_size, shuffle=False))
