"""Copy known existing weights from an original project, without modifying it."""
import argparse
from pathlib import Path
import hashlib
import shutil

def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sources = [(args.source / 'saved_models' / b / 'netG_BIA_0.pth',
                root / 'checkpoints/bia' / b / 'netG_BIA_0.pth') for b in ['vgg16','vgg19','res152','dense169']]
    sources.extend((p, root / 'checkpoints/targets/dcl' / p.name)
                   for p in (args.source / 'DCL_finegrained/model').glob('*.pth'))
    for src, dest in sources:
        if not src.is_file():
            print('MISSING:', src)
            continue
        if dest.exists():
            if sha256(src) != sha256(dest):
                raise FileExistsError(f'Refusing to overwrite different contents: {dest}')
            print('ALREADY COPIED:', dest.name)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        assert sha256(src) == sha256(dest)
        print('COPIED:', dest.name)

if __name__ == '__main__':
    main()
