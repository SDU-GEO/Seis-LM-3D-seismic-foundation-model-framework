import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
import warnings


warnings.filterwarnings('ignore')

class SeismicLoader(Dataset):
    def __init__(self, args, root_path, data_path, model_path, flag='train',  scale=True):

        self.args = args
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        self.scale = scale
        self.data_path = data_path
        self.__read_data__(root_path, data_path, model_path)

    def __read_data__(self, root_path, data_path, model_path):
        data = np.load(os.path.join(root_path, data_path))
        label = np.load(os.path.join(root_path, model_path))
        train_num = int(data.shape[0] * 0.8)
        val_num = int(data.shape[0] * 0.1)
        test_num = int(data.shape[0] * 0.1)
        border1s = [0, train_num, train_num + val_num]
        border2s = [train_num, train_num + val_num, data.shape[0]]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        self.data_x = data[border1:border2, :, :]
        self.data_y = label[border1:border2, :, :]


    def __getitem__(self, index):
        seq_x = self.data_x[index, :, :]
        seq_y = self.data_y[index, :, :]

        return seq_x, seq_y


    def __len__(self):
        return len(self.data_x)


