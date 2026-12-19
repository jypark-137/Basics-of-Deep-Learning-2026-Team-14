"""Single-model routing, opt-in evaluation and failure behavior without GPU."""
import subprocess
import sys
import unittest

from . import test_workflow as workflow_fixture
from .. import common, improve, run_single


class SingleMethodChecks(unittest.TestCase):
    def setUp(self):
        self.fixture = workflow_fixture.WorkflowChecks(methodName='runTest')
        self.fixture.setUp()
        self.root = self.fixture.root
        self.reference = self.fixture.anchor(self.root/'input')
        self.settings = dict(improve.DEFAULTS, checkpoint=str(self.fixture.base),
                             config=str(self.fixture.config), data_root=str(self.fixture.data), device='cpu')
        self.calls = []

    def tearDown(self):
        self.fixture.tearDown()

    def backend(self, command, fixed, importance, compensation):
        self.calls.append((command, importance, compensation))
        out = common.path(command[command.index('--out-dir')+1])
        out.mkdir(parents=True)
        if command[0] == 'prune':
            (out/'edge.pth').write_bytes(b'protocol fixture, not model weights')
            common.write_json(out/'ofp_report.json', {})
        else:
            common.write_json(out/'comparison.json', {'status':'complete'})
            (out/'comparison.md').write_text('protocol fixture')

    def test_each_method_only_prunes_one_requested_model_without_evaluation(self):
        for method, expected in run_single.METHODS.items():
            with self.subTest(method=method):
                self.calls.clear()
                out = self.root/method
                result = run_single.execute(self.settings, self.reference, out, method,
                    backend=self.backend, crop_collector=self.fixture.crops)
                self.assertEqual(len(self.calls), 1)
                command, importance, compensation = self.calls[0]
                self.assertEqual((importance, compensation), expected)
                self.assertEqual(command[0], 'prune')
                self.assertTrue((out/method/'edge.pth').is_file())
                self.assertFalse((out/'comparison').exists())
                self.assertFalse(result['evaluated'])

    def test_evaluation_only_includes_selected_model(self):
        for method in run_single.METHODS:
            with self.subTest(method=method):
                self.calls.clear()
                out = self.root/('evaluate_'+method)
                run_single.execute(self.settings, self.reference, out, method, evaluate=True,
                    backend=self.backend, crop_collector=self.fixture.crops)
                self.assertEqual([c[0][0] for c in self.calls], ['prune','compare'])
                command = self.calls[1][0]
                edges = command[command.index('--edge')+1:command.index('--out-dir')]
                self.assertEqual(edges, [method+'='+str(out/method/'edge.pth')])

    def test_dry_run_does_not_collect_or_create_output(self):
        def forbidden(*args):
            self.fail('Dry-run executed ML')
        out = self.root/'dry'
        run_single.execute(self.settings, self.reference, out, 'combined', dry_run=True,
                           backend=forbidden, crop_collector=forbidden)
        self.assertFalse(out.exists())

    def test_failure_marks_run_failed_and_never_evaluates(self):
        def fail(*args):
            raise RuntimeError('simulated pruning error')
        out = self.root/'failure'
        with self.assertRaisesRegex(RuntimeError, 'simulated'):
            run_single.execute(self.settings, self.reference, out, 'taylor', evaluate=True,
                               backend=fail, crop_collector=self.fixture.crops)
        self.assertEqual(common.read_json(out/'state.json')['status'], 'failed')
        self.assertFalse((out/'experiment_result.json').exists())
        self.assertFalse((out/'comparison').exists())

    def test_rejects_existing_output_and_non_train_crops(self):
        out = self.root/'existing'
        out.mkdir()
        marker = out/'keep.txt'
        marker.write_text('keep')
        with self.assertRaises(FileExistsError):
            run_single.execute(self.settings, self.reference, out, 'taylor')
        self.assertEqual(marker.read_text(), 'keep')
        with self.assertRaisesRegex(ValueError, 'train'):
            run_single.execute(self.settings, self.reference, self.root/'bad_split', 'taylor',
                backend=self.backend, crop_collector=lambda s:{'metadata':{'source_split':'val'}})
        self.assertFalse(self.calls)

    def test_help_without_ml_environment(self):
        result = subprocess.run([sys.executable,'-m','nuwa.experiments.run_single','--help'],
                                cwd=common.PROJECT_ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--evaluate', result.stdout)
        self.assertIn('--dry-run', result.stdout)


if __name__ == '__main__':
    unittest.main()
