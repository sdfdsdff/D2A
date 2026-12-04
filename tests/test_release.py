import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from d2a.config import PRESETS, percentages, resolve

class ReleaseTests(unittest.TestCase):
    def test_metric_denominators(self):
        result = percentages(100, 80, 30, 55)
        self.assertEqual(result['asr_all_pct'], 70)
        self.assertEqual(result['asr_clean_correct_pct'], 68.75)
        self.assertIsNone(percentages(3, 0, 0, 0)['asr_clean_correct_pct'])
        with self.assertRaises(ValueError):
            percentages(0, 0, 0, 0)

    def test_entrypoint_help_without_training_dependencies(self):
        for script in ['train.py','evaluate.py','check_assets.py','tools/copy_local_assets.py']:
            result = subprocess.run([sys.executable, str(ROOT/script), '--help'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_paper_layers_and_explicit_checkpoint_constructors(self):
        expected = {'vgg16':[26,16], 'vgg19':[30,27], 'res152':[9,14], 'dense169':[4,10]}
        for name, spec in PRESETS.items():
            self.assertEqual(spec['layers'], expected[name])
            for role in ['cd','fd']:
                path = ROOT / (spec[role+'_module'].replace('.', '/') + '.py')
                tree = ast.parse(path.read_text(encoding='utf-8'))
                cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name == spec['class'])
                constructor = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == '__init__')
                self.assertIn('checkpoint', [a.arg for a in constructor.args.args])
                for n in ast.walk(tree):
                    if isinstance(n,ast.Call) and ast.unparse(n.func) == 'torch.load':
                        self.assertEqual(ast.unparse(n.args[0]), 'checkpoint')
                        self.assertIn('map_location', [k.arg for k in n.keywords])

    def test_portable_path_resolution(self):
        self.assertEqual(resolve('checkpoints/test.pth'), ROOT / 'checkpoints/test.pth')

    def test_missing_weights_fail_before_training_import(self):
        result = subprocess.run([sys.executable, str(ROOT/'train.py'), '--backbone','vgg16',
                                 '--train-dir','missing', '--cd-checkpoint','missing.pth','--check-only'],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Required checkpoints are missing', result.stderr)
        self.assertNotIn("No module named 'torch'", result.stderr)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch not installed in validation runtime')
    def test_generator_projection_and_gradient(self):
        import torch
        from generator import GeneratorResnet
        torch.set_num_threads(1)
        for size, inception in [(32,False),(96,False),(299,True)]:
            generator = GeneratorResnet(inception=inception).eval()
            x = torch.rand(1,3,size,size)
            y = generator(x)
            self.assertEqual(y.shape, x.shape)
            adv = torch.minimum(torch.maximum(y,x-10/255),x+10/255).clamp(0,1)
            self.assertLessEqual((adv-x).abs().max().item(),10/255+1e-6)
            if size == 32:
                adv.sum().backward()
                self.assertTrue(any(p.grad is not None for p in generator.parameters()))

if __name__ == '__main__':
    unittest.main()
