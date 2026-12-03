"""
Global气象数据集加载器
"""
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


def get_global_dataloaders(data_path, seq_len=96, pred_len=24, batch_size=32):
    """获取Global数据集的DataLoader"""
    # 读取数据
    df = pd.read_csv(data_path)
    
    # 特征列
    feature_cols = ['temp_mean', 'wind_max', 'pressure', 'precip', 
                   'humidity', 'cloud', 'feels_like', 'uv_index']
    data = df[feature_cols].values.astype(np.float32)
    
    # 归一化
    scaler = StandardScaler()
    data = scaler.fit_transform(data)
    
    # 划分数据集 (70% train, 15% val, 15% test)
    n = len(data)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)
    
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    # 创建Dataset和DataLoader
    train_dataset = GlobalWeatherDataset(train_data, seq_len, pred_len)
    val_dataset = GlobalWeatherDataset(val_data, seq_len, pred_len)
    test_dataset = GlobalWeatherDataset(test_data, seq_len, pred_len)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, scaler


class GlobalWeatherDataset(Dataset):
    def __init__(self, data, seq_len, pred_len):
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len
    
    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1
    
    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + self.seq_len:idx + self.seq_len + self.pred_len]
        return torch.FloatTensor(x), torch.FloatTensor(y)
