"""Testes locais sem download. python -m unittest discover -s tests -p test_linear_protocol.py"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from torch import nn

from data_loader.linear_data import SIZES
from models.linear import DLinear, NLinear
from training.engine_linear import run_long, run_m3, scores, select_epoch, windows

torch.set_num_threads(1)
CFG = SimpleNamespace(train_epochs=3, batch_size=16, kernel_size=25, learning_rate=.001,
                      device="cpu", patience=0, lookback=12)


class TestLinearProtocol(unittest.TestCase):
    def test_shapes_short_series_and_channels(self):
        for model in (DLinear(12,18),NLinear(12,18)):
            a=torch.randn(4,12,3)
            b=a.clone()
            b[:,:,1:] += 100
            self.assertEqual(model(a).shape,(4,18,3))
            torch.testing.assert_close(model(a)[:,:,0],model(b)[:,:,0])

    def test_decomposition(self):
        model=DLinear(4,2,kernel_size=3)
        seq=torch.tensor([[[1.,4.,10.,13.]]])
        resid,trend=model.decompose(seq)
        torch.testing.assert_close(trend,torch.tensor([[[2.,5.,9.,12.]]]))
        torch.testing.assert_close(trend+resid,seq)
        with self.assertRaises(ValueError):
            DLinear(12,18,kernel_size=2)

    def test_translation(self):
        model=NLinear(8,4)
        x=torch.randn(4,8,3)
        torch.testing.assert_close(model(x+5),model(x)+5)

    def test_windows(self):
        total=0
        for n in SIZES.values():
            a=int(.6*n)
            b=a+int(.2*n)
            z=torch.arange(n)[:,None]
            for h in [96,192,336,720]:
                x,y=windows(z,h,a,h,h,1)
                self.assertEqual(len(x),a-2*h+1)
                self.assertEqual(int(y[-1,-1,0]),a-1)
                self.assertEqual(int(x[1,0,0]),1)
                xv,yv=windows(z,a,b,h,h,1)
                self.assertEqual(len(xv),b-a-h+1)
                torch.testing.assert_close(xv[0],z[a-h:a])
                torch.testing.assert_close(yv[0],z[a:a+h])
                xt,yt=windows(z,b,n,h,h,h)
                self.assertEqual(len(xt),(n-b)//h)
                total+=len(xt)
                for i in range(len(xt)):
                    start=b+i*h
                    torch.testing.assert_close(xt[i],z[start-h:start])
                    torch.testing.assert_close(yt[i],z[start:start+h])
        self.assertEqual(total,810)

    def test_metrics_and_zero(self):
        y=np.array([[0.,1.,2.,-1.]])
        p=np.array([[0.,3.,1.,1.]])
        m,pred=scores(y,(p-25)/2,25,2)
        np.testing.assert_allclose(pred,p)
        self.assertAlmostEqual(m["MSE"],9/16)
        self.assertAlmostEqual(m["MAE"],5/8)
        self.assertAlmostEqual(m["sMAPE_pct"],(100+200/3+200)/4)

    def test_earlier_best_state_is_restored(self):
        module=nn.Linear(1,1,bias=False)
        def set_weight(*args):
            with torch.no_grad():
                module.weight.fill_(next(weights))
        weights=iter((3.,1.,2.))
        val=(torch.ones(1,1,1),torch.zeros(1,1,1))
        with patch("training.engine_linear.fit_epoch", side_effect=set_weight):
            epoch,trace=select_epoch(module,val,val,0,CFG)
        self.assertEqual((epoch,trace),(2,[9.,1.,4.]))
        self.assertEqual(module.weight.item(),1.)

    def test_long_test_isolation(self):
        x=np.sin(np.arange(200)/9)+4
        y=x.copy()
        y[160:]+=25
        for name in ("DLinear","NLinear"):
            first=run_long(x,name,8,0,CFG,42)
            second=run_long(y,name,8,0,CFG,42)
            self.assertEqual(first[1],second[1])
            self.assertAlmostEqual(first[0]["scale_mean"],np.mean(x[:120]))
            np.testing.assert_allclose(first[3][0],second[3][0])
            self.assertNotEqual(first[0]["MAE"],second[0]["MAE"])

    def test_m3_official(self):
        history=np.arange(48,dtype=float)
        for name in ("DLinear","NLinear"):
            a=run_m3(history,np.arange(18),name,18,12,CFG,42)
            b=run_m3(history,np.arange(18)+100,name,18,12,CFG,42)
            self.assertEqual(a[0]["train_windows"],1)
            self.assertEqual(a[0]["train_windows_refit"],19)
            self.assertEqual(a[0]["validation_MSE"],min(a[1]))
            self.assertEqual(a[1],b[1])
            np.testing.assert_allclose(a[3],b[3])
            with self.assertRaises(ValueError):
                run_m3(history[:-1],np.arange(18),name,18,12,CFG,42)


if __name__=="__main__":
    unittest.main()
