"""D2A generator fine-tuning, adapted from the four best_result_py scripts."""
import argparse
import importlib
import json
import random
from pathlib import Path
from d2a.config import PRESETS, resolve, require_files

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone', choices=PRESETS, required=True)
    p.add_argument('--train-dir', required=True, help='ImageNet validation set in ImageFolder layout')
    p.add_argument('--cd-checkpoint')
    p.add_argument('--fd-checkpoint')
    p.add_argument('--init-generator', help='BIA initialization, required for paper protocol')
    p.add_argument('--output-dir', default='outputs')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--eps', type=float, default=10, help='L-infinity budget in pixel units (divided by 255)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num-workers', type=int, default=0, help='0 is portable on Windows; use 4 for original setting')
    p.add_argument('--max-batches', type=int, help='Smoke test only; not a paper reproduction')
    p.add_argument('--check-only', action='store_true', help='Validate required paths without importing torch')
    return p

def main():
    p = parser()
    args = p.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.num_workers < 0 or not 0 <= args.eps <= 255 or args.lr <= 0:
        p.error('Invalid batch size, epochs, workers, epsilon or learning rate')
    if args.max_batches is not None and args.max_batches < 1:
        p.error('--max-batches must be positive')
    spec = PRESETS[args.backbone]
    cd = args.cd_checkpoint or spec['cd_checkpoint']
    fd = args.fd_checkpoint or spec['fd_checkpoint']
    init = args.init_generator or spec['init_generator']
    require_files([cd, fd, init])
    data_path = resolve(args.train_dir)
    if not data_path.is_dir():
        raise FileNotFoundError(f'ImageFolder directory does not exist: {data_path}')
    if args.check_only:
        print(json.dumps({'backbone': args.backbone, 'layers': spec['layers'], 'paths': 'present'}, indent=2))
        return

    import numpy as np
    import torch
    from torch import nn
    from torchvision import datasets, transforms
    from tqdm import tqdm
    from generator import GeneratorResnet

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; select --device cpu for a functional smoke test')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    models = []
    for role, checkpoint in [('cd', cd), ('fd', fd)]:
        module = importlib.import_module(spec[role + '_module'])
        model = getattr(module, spec['class'])(str(resolve(checkpoint))).to(device).eval()
        # Surrogates are fixed. Gradients still propagate through their adversarial inputs.
        model.requires_grad_(False)
        models.append(model)
    netG = GeneratorResnet().to(device)
    netG.load_state_dict(torch.load(resolve(init), map_location='cpu', weights_only=True), strict=True)
    optimizer = torch.optim.Adam(netG.parameters(), lr=args.lr, betas=(0.5, 0.999))
    dataset = datasets.ImageFolder(str(data_path), transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()]))
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                                        num_workers=args.num_workers, pin_memory=device.type == 'cuda')
    out = resolve(args.output_dir) / args.backbone
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run.json').exists():
        raise FileExistsError(f'Use a fresh --output-dir; run already exists in {out}')
    metadata = dict(vars(args), preset=spec, dataset_samples=len(dataset),
                    torch_version=torch.__version__, cd_checkpoint=str(resolve(cd)),
                    fd_checkpoint=str(resolve(fd)), init_generator=str(resolve(init)))
    (out / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    eps = args.eps / 255.0
    with (out / 'train.jsonl').open('w', encoding='utf-8') as log:
        for epoch in range(args.epochs):
            netG.train()
            for i, (images, _) in enumerate(tqdm(loader, desc=f'Epoch {epoch}')):
                images = images.to(device)
                optimizer.zero_grad(set_to_none=True)
                adv = torch.minimum(torch.maximum(netG(images), images - eps), images + eps).clamp(0, 1)
                losses = []
                for model, layer in zip(models, spec['layers']):
                    adv_features = model((adv - mean) / std)[layer]
                    with torch.no_grad():
                        clean_features = model((images - mean) / std)[layer]
                    losses.append(torch.cosine_similarity(adv_features.flatten(1), clean_features.flatten(1)).mean())
                loss = losses[0] + losses[1]  # lambda_1 = lambda_2 = 1
                loss.backward()
                optimizer.step()
                log.write(json.dumps({'epoch': epoch, 'batch_index': i, 'loss': loss.item()}) + '\n')
                # Original scripts save at zero-based batch indices 3000 and 6000.
                if i > 0 and i % 3000 == 0:
                    torch.save(netG.state_dict(), out / f'netG_epoch{epoch}_batch{i}.pth')
                if args.max_batches is not None and i + 1 >= args.max_batches:
                    break
            suffix = 'smoke' if args.max_batches is not None else 'final'
            torch.save(netG.state_dict(), out / f'netG_epoch{epoch}_{suffix}.pth')
    print(f'Saved generator checkpoints to {out}')

if __name__ == '__main__':
    main()
