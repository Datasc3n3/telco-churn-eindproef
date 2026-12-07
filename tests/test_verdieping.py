import unittest
import numpy as np
import pandas as pd
from churn_verdieping import load_data,pipeline,decision,choose,DEMO
from predict import score

class TestChurn(unittest.TestCase):
    def test_data(self):
        X,y=load_data();self.assertEqual(len(X),7043);self.assertEqual(y.sum(),1869);self.assertNotIn('customerID',X);self.assertFalse(X.isna().any().any())
    def test_finance(self):
        d=decision([0,0,1,1],[.1,.8,.2,.9],.5,value=100,retention=.5,cost=10)
        self.assertEqual((d['TP'],d['FP'],d['FN'],d['TN']),(1,1,1,1));self.assertEqual(d['netto_per_1000'],7500)
    def test_no_contact(self):
        t,d=choose([0,1],[.2,.9],cost=1000);self.assertEqual(d['netto_per_1000'],0)
    def test_predict(self):
        X,y=load_data();X=X.drop(columns=DEMO);m=pipeline('Logistic Regression',X).fit(X,y);a={'features':list(X.columns),'pipeline':m,'threshold':.29};r=score(X.iloc[:10],a);self.assertTrue(r.risicoscore.between(0,1).all());np.testing.assert_array_equal(r.contactadvies,r.risicoscore>=.29)
        with self.assertRaises(ValueError):score(X.drop(columns='tenure').iloc[:1],a)

if __name__=='__main__':unittest.main()
