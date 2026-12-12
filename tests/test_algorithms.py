import unittest
import torch
import numpy as np
from src.aggregations import average, fednova, align_mlp
from src.model import FraudMLP,flatten,load_vector
from src.defenses import defend
from src.attacks import apply_data_poisoning,poison_dataset_backdoor

class Tests(unittest.TestCase):
    def test_fednova(self):
        w=torch.tensor([0.,0.]); v=[torch.tensor([1.,2.]),torch.tensor([3.,4.]),torch.tensor([5.,6.])]
        self.assertTrue(torch.allclose(average(v,[2,3,4]),fednova(w,v,[2,3,4],[5,5,5])))
        self.assertFalse(torch.allclose(average(v,[2,3,4]),fednova(w,v,[2,3,4],[1,3,5])))
    def test_fedma_permutation(self):
        torch.manual_seed(5); model=FraudMLP(); ref=flatten(model); m=load_vector(FraudMLP(),ref)
        with torch.no_grad():
            p=torch.randperm(128); m.net[0].weight.copy_(m.net[0].weight[p].clone());m.net[0].bias.copy_(m.net[0].bias[p].clone());m.net[3].weight.copy_(m.net[3].weight[:,p].clone())
            p=torch.randperm(64);m.net[3].weight.copy_(m.net[3].weight[p].clone());m.net[3].bias.copy_(m.net[3].bias[p].clone());m.net[6].weight.copy_(m.net[6].weight[:,p].clone())
        x=torch.randn(30,43);model.eval();m.eval();self.assertTrue(torch.allclose(model(x),m(x),atol=1e-6))
        aligned,n=align_mlp(flatten(m),ref,43);self.assertGreater(n,0);self.assertTrue(torch.allclose(ref,aligned))
    def test_defenses(self):
        w=torch.zeros(2); vs=[torch.tensor([1.,0.]),torch.tensor([1.1,0.]),torch.tensor([100.,0.])]
        clipped,info,_=defend('clipping',w,vs,[1,1,1],1.);self.assertLessEqual(float(clipped.norm()),1.00001);self.assertEqual(info['clipped_clients'],2)
        median,_,_=defend('median',w,vs,[1,1,1],1.);self.assertTrue(torch.allclose(median,vs[1]))
        krum,info,_=defend('krum',w,vs,[1,1,1],1.);self.assertFalse(info['krum_theory_valid']);self.assertIn(info['selected_client'],[1,2])
    def test_data_copy(self):
        x=np.zeros((8,12),dtype='float32');y=np.array([0,0,0,0,1,1,1,1]); original=y.copy()
        _,p=apply_data_poisoning(x,y,.5);self.assertEqual(p.sum(),2);self.assertTrue(np.array_equal(y,original))
        xb,yb=poison_dataset_backdoor(x,y,.5);self.assertEqual(yb.sum(),2);self.assertEqual(np.count_nonzero(xb),4);self.assertEqual(np.count_nonzero(x),0)
if __name__=='__main__':unittest.main()
