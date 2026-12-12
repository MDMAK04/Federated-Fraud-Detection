import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from experiments import run as exp

class RecoveryTests(unittest.TestCase):
    def test_divergence_and_skip(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); folder=root/'security'/'test'; folder.mkdir(parents=True)
            torch.save({'signature':'sig','round':2,'history':[{'round':1,'f1':.2},{'round':2,'f1':.3}]},folder/'checkpoint.pt')
            args=(root,'security','test','fedavg',[3]*3,None,None,None,None,None,'sig')
            with patch.object(exp,'run_one',side_effect=FloatingPointError('test')) as run:
                self.assertIsNone(exp.run_job(*args)); self.assertIsNone(exp.run_job(*args)); self.assertEqual(run.call_count,1)
            failure=json.loads((folder/'failure.json').read_text())
            self.assertEqual(failure['last_completed_round'],2)
            self.assertEqual(failure['signature'],'sig')
            self.assertFalse((folder/'metrics.json').exists())
            self.assertTrue((folder/'history.csv').exists())
    def test_other_errors_propagate(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(exp,'run_one',side_effect=ValueError('test')):
                with self.assertRaises(ValueError):
                    exp.run_job(Path(d),'security','test','fedavg',[3]*3,None,None,None,None,None,'sig')
            self.assertFalse((Path(d)/'security'/'test'/'failure.json').exists())
