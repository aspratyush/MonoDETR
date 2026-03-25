import torch
import numpy as np
from torch.utils.data import DataLoader
from lib.datasets.kitti.kitti_dataset import KITTI_Dataset


# init datasets and dataloaders
def my_worker_init_fn(worker_id):
    np.random.seed(np.random.get_state()[1][0] + worker_id)


def build_dataloader(cfg, workers=4):
    # perpare dataset
    if cfg['type'] == 'KITTI':
        train_set = KITTI_Dataset(split=cfg['train_split'], cfg=cfg)
        eval_set  = KITTI_Dataset(split=cfg['test_split'], cfg=cfg)
    else:
        raise NotImplementedError("%s dataset is not supported" % cfg['type'])

    # prepare dataloader
    train_loader = DataLoader(dataset=train_set,
                              batch_size=cfg['batch_size'],
                              num_workers=workers,
                              worker_init_fn=my_worker_init_fn,
                              shuffle=True,
                              pin_memory=False,
                              drop_last=False)
    eval_loader = DataLoader(dataset=eval_set,
                             batch_size=cfg['batch_size'],
                             num_workers=workers,
                             worker_init_fn=my_worker_init_fn,
                             shuffle=False,
                             pin_memory=False,
                             drop_last=False)

    # Optional visualisation loader (separate split, typically 'test').
    vis_split = cfg.get('vis_split')
    vis_loader = None
    if vis_split and vis_split != cfg['test_split']:
        if cfg['type'] == 'KITTI':
            vis_set = KITTI_Dataset(split=vis_split, cfg=cfg)
        vis_loader = DataLoader(dataset=vis_set,
                                batch_size=cfg['batch_size'],
                                num_workers=workers,
                                worker_init_fn=my_worker_init_fn,
                                shuffle=False,
                                pin_memory=False,
                                drop_last=False)

    return train_loader, eval_loader, vis_loader
