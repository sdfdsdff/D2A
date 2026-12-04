"""Evaluate a D2A generator on the seven target domains or ImageNet CNNs."""
import argparse
import json
from d2a.config import resolve, load_paths, require_files, percentages

DOMAINS = ['cifar10', 'cifar100', 'stl10', 'svhn', 'dcl_cub', 'dcl_car', 'dcl_air', 'imagenet']

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--domains', nargs='+', choices=DOMAINS, default=DOMAINS[:7])
    p.add_argument('--paths', default='configs/paths.example.json')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, help='Default: DCL 6, coarse domains 128, ImageNet 16')
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--eps', type=float, default=10)
    p.add_argument('--max-batches', type=int, help='Smoke test only')
    p.add_argument('--output', default='outputs/evaluation.json')
    p.add_argument('--imagenet-models', nargs='+', default=['vgg16','vgg19','resnet50','resnet152','densenet121','densenet169','inception_v3'],
                   choices=['vgg16','vgg19','resnet50','resnet152','densenet121','densenet169','inception_v3'])
    args = p.parse_args()
    if (args.batch_size is not None and args.batch_size < 1) or args.num_workers < 0 or not 0 <= args.eps <= 255:
        p.error('Invalid batch size, workers or epsilon')
    if args.max_batches is not None and args.max_batches < 1:
        p.error('--max-batches must be positive')
    require_files([args.checkpoint])
    paths = load_paths(args.paths)
    output = resolve(args.output)
    if output.exists():
        raise FileExistsError(f'Results already exist: {output}; choose another --output')
    # DCL configuration is read lazily and inherited by Windows DataLoader workers.
    import os
    os.environ['D2A_PATHS'] = str(resolve(args.paths))
    import torch
    from torch import nn
    from torchvision import datasets, transforms, models
    from tqdm import tqdm
    from generator import GeneratorResnet
    from utee.Normalize import Normalize
    from utee import selector
    device = torch.device(args.device)
    netG = GeneratorResnet().to(device).eval()
    netG.load_state_dict(torch.load(resolve(args.checkpoint), map_location='cpu', weights_only=True), strict=True)
    results = []
    eps = args.eps / 255.0
    for domain in args.domains:
        fine = domain.startswith('dcl_')
        batch_size = args.batch_size or (6 if fine else 16 if domain == 'imagenet' else 128)
        if domain == 'imagenet':
            targets = args.imagenet_models
        elif fine:
            targets = ['resnet50', 'senet154', 'se_resnet101']
        else:
            targets = [domain]
        # Evaluate one target at a time to avoid holding seven ImageNet models on the GPU.
        for target in targets:
            if domain == 'imagenet':
                size = 299 if target == 'inception_v3' else 224
                kwargs = {'transform_input': False} if target == 'inception_v3' else {}
                model = nn.Sequential(Normalize([.485,.456,.406],[.229,.224,.225]),
                                      getattr(models, target)(weights='IMAGENET1K_V1', **kwargs)).to(device).eval()
                dataset = datasets.ImageFolder(str(resolve(paths['imagenet_val'])), transforms.Compose([
                    transforms.Resize(256 if size == 224 else 342), transforms.CenterCrop(size), transforms.ToTensor()]))
                loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers)
                netG.inception = target == 'inception_v3'
            elif fine:
                from d2a.targets import dcl_target
                model, fetcher = dcl_target(domain, target, paths, device)
                loader = fetcher(batch_size=batch_size, num_workers=args.num_workers)
                netG.inception = False
            else:
                model, fetcher, _ = selector.select(domain, cuda=False, model_root=str(resolve(paths['target_weights'])))
                model = model.to(device).eval()
                loader = fetcher(batch_size=batch_size, data_root=str(resolve(paths['coarse_data'])),
                                 train=False, val=True, num_workers=args.num_workers)
                netG.inception = False
            total = clean_correct = adv_correct = flipped_correct = 0
            with torch.no_grad():
                for i, (images, labels) in enumerate(tqdm(loader, desc=f'{domain}/{target}')):
                    images = images.to(device)
                    labels = torch.as_tensor(labels, dtype=torch.long, device=device)
                    adv = torch.minimum(torch.maximum(netG(images), images - eps), images + eps).clamp(0, 1)
                    def predict(x):
                        scores = model(x)
                        if fine:
                            n = {'dcl_cub':200, 'dcl_car':196, 'dcl_air':100}[domain]
                            scores = scores[0] + scores[1][:, :n] + scores[1][:, n:2*n]
                        return scores.argmax(1)
                    clean_ok = predict(images).eq(labels)
                    adv_ok = predict(adv).eq(labels)
                    total += labels.numel()
                    clean_correct += clean_ok.sum().item()
                    adv_correct += adv_ok.sum().item()
                    flipped_correct += (clean_ok & ~adv_ok).sum().item()
                    if args.max_batches is not None and i + 1 >= args.max_batches:
                        break
            row = dict(domain=domain, target=target, **percentages(total, clean_correct, adv_correct, flipped_correct))
            results.append(row)
            print(json.dumps(row))
            del model, loader
    # Report both target-macro and domain-macro means explicitly (DCL has three targets).
    by_domain = {d: [r['asr_all_pct'] for r in results if r['domain'] == d] for d in args.domains}
    report = {'arguments': vars(args), 'torch_version': torch.__version__, 'results': results,
              'aasr_target_macro_pct': sum(r['asr_all_pct'] for r in results) / len(results),
              'aasr_domain_macro_pct': sum(sum(v)/len(v) for v in by_domain.values()) / len(by_domain)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Results written to {output}')

if __name__ == '__main__':
    main()
