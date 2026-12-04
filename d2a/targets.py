"""DCL target loader adapted from DCL_finegrained/model.py, with strict key checks."""
from .config import resolve, require_files

def dcl_target(domain, backbone, paths, device):
    import torch
    from torch import nn
    from DCL_finegrained import config, LoadModel, dataset
    from utee.Normalize import Normalize
    name = {'dcl_cub':'CUB','dcl_car':'STCAR','dcl_air':'AIR'}[domain]
    cfg = config.LoadConfig(name, name, [7,7], backbone, 'test')
    cfg.cls_2xmul = True
    model = LoadModel.MainModel(cfg)
    filenames = {
        'CUB': ['CUB_Res_87.35.pth','CUB_SENet_86.81.pth','CUB_SE_86.56.pth'],
        'STCAR': ['STCAR_Res_94.35.pth','STCAR_SENet_93.36.pth','STCAR_SE_92.97.pth'],
        'AIR': ['AIR_Res_92.23.pth','AIR_SENet_92.08.pth','AIR_SE_91.90.pth']}
    path = resolve(paths['dcl_weights']) / filenames[name][['resnet50','senet154','se_resnet101'].index(backbone)]
    require_files([path])
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = {k.removeprefix('module.'): v for k,v in state.items()}
    model.load_state_dict(state, strict=True)
    wrapped = nn.Sequential(Normalize([.485,.456,.406],[.229,.224,.225]), model).to(device).eval()
    return wrapped, getattr(dataset, {'dcl_cub':'get_cub','dcl_car':'get_car','dcl_air':'get_air'}[domain])
