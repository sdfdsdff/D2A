"""List missing reproduction assets without importing PyTorch or downloading files."""
import argparse
import json
from d2a.config import PRESETS, resolve, load_paths

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone', choices=list(PRESETS) + ['all'], default='all')
    p.add_argument('--paths', default='configs/paths.example.json')
    args = p.parse_args()
    rows = []
    for name, spec in PRESETS.items():
        if args.backbone not in ('all', name):
            continue
        for field in ['cd_checkpoint','fd_checkpoint','init_generator']:
            path = resolve(spec[field])
            rows.append({'asset': name + '/' + field, 'path': spec[field], 'present': path.is_file()})
    paths = load_paths(args.paths)
    for name in ['imagenet_val','CUB_images','STCAR_images','AIR_images']:
        rows.append({'asset':name, 'path':paths[name], 'present':resolve(paths[name]).is_dir()})
    print(json.dumps(rows, indent=2))
    return 0 if all(r['present'] for r in rows) else 1

if __name__ == '__main__':
    raise SystemExit(main())
