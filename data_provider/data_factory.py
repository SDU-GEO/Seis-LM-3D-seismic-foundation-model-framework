from data_provider.data_loader import SeismicLoader
from torch.utils.data import DataLoader

data_dict = {
    'Seismic': SeismicLoader
}


def data_provider(args, flag):
    Data = data_dict[args.data]

    shuffle_flag = False if flag == 'test' else True
    drop_last = True
    batch_size = args.batch_size

    data_set = Data(
        args = args,
        root_path=args.root_path,
        flag=flag,
        data_path=args.data_path,
        model_path = args.model_path
    )
    print(flag, len(data_set))

    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last)

    return data_set, data_loader
