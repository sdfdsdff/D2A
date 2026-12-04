"""Check syntax, copy provenance, and optionally original source preservation."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    errors, archive_errors = [], []
    checked = 0
    for path in root.rglob('*.py'):
        if '__pycache__' in path.parts:
            continue
        try:
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
            checked += 1
        except (SyntaxError, UnicodeError) as e:
            (archive_errors if 'archive' in path.parts else errors).append(str(e))
    entries = json.loads((root/'docs/source_manifest.json').read_text(encoding='utf-8'))
    changed_copies = []
    verified_forwards = 0
    for item in entries:
        copied = root/item['destination']
        if not copied.is_file():
            errors.append('Missing copied file: ' + item['destination'])
            continue
        if sha256(copied) != item['source_sha256']:
            changed_copies.append(item['destination'])
        if args.source_root:
            original = args.source_root/item['source']
            if not original.is_file() or sha256(original) != item['source_sha256']:
                errors.append('Source changed: ' + item['source'])
            if item['destination'].startswith('model_layer/') and original.is_file():
                def forwards(path):
                    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
                    return [ast.dump(n, include_attributes=False) for n in ast.walk(tree)
                            if isinstance(n, ast.FunctionDef) and n.name == 'forward']
                if forwards(original) != forwards(copied):
                    errors.append('Surrogate forward implementation changed: ' + item['destination'])
                else:
                    verified_forwards += 1
    report = {'python_files_parsed': checked, 'copied_source_files':len(entries),
              'source_files_verified': len(entries) if args.source_root else 0,
              'surrogate_forward_files_verified': verified_forwards,
              'modified_release_copies':changed_copies, 'errors':errors,
              'archived_source_syntax_errors':archive_errors,
              'numerical_reproduction_verified':False}
    (root/'docs/validation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    raise SystemExit(bool(errors))

if __name__ == '__main__':
    main()
