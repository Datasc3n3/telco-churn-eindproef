import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from churn_verdieping import load_data, pipeline, decision, DEMO
from business_analyse import bate, break_even, random_verwachting, groepsscore, top_k, run_consistent
from predict import score

class TestBusiness(unittest.TestCase):
    def test_vaste_bate_en_marge(self):
        self.assertAlmostEqual(bate(304,592,1409),20909.2405961675)
        self.assertAlmostEqual(bate(304,592,1409,marge=.5),-49.28317955997)
        self.assertEqual(bate(0,0,10),0)
        self.assertEqual(bate(0,2,10),-10000)
        with self.assertRaises(ValueError): bate(3,2,10)
        with self.assertRaises(ValueError): bate(1,2,10,marge=1.1)
    def test_break_even(self):
        r,m=break_even(304,592)
        self.assertAlmostEqual(bate(304,592,1409,retentie=r),0)
        self.assertAlmostEqual(bate(304,592,1409,marge=m),0)
        self.assertTrue(np.isnan(break_even(0,0)[0]))
    def test_uniform(self):
        r=random_verwachting([1,0,0,1],2)
        self.assertEqual((r['TP'],r['FP'],r['FN'],r['TN']),(1,1,1,1))
        self.assertAlmostEqual(r['netto_per_1000'],bate(1,2,4))
    def test_groepsscore_fallback_en_budget(self):
        tr=pd.DataFrame({'Contract':['a','a','b']})
        y=pd.Series([1,0,1])
        np.testing.assert_allclose(groepsscore(tr,y,pd.DataFrame({'Contract':['a','c','b']}),['Contract']),[.5,2/3,1])
        np.testing.assert_array_equal(top_k([.8,.8,.8],[4,1,2],2),[False,True,True])
    def test_geldig_modelnaam(self):
        X,_=load_data()
        with self.assertRaises(ValueError): pipeline('fout',X)

class TestDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X,y=load_data()
        X=X.drop(columns=DEMO)
        cls.X=X
        cls.artifact={'features':list(X.columns),'pipeline':pipeline('Logistic Regression',X).fit(X,y),'threshold':.29}
    def test_valid_id_en_scores(self):
        df=self.X.iloc[:3].assign(customerID=['x','y','z'])
        r=score(df,self.artifact)
        self.assertEqual(r.customerID.tolist(),['x','y','z'])
        np.testing.assert_allclose(r.risicoscore,self.artifact['pipeline'].predict_proba(df[self.artifact['features']])[:,1])
    def test_invalid_inputs(self):
        df=self.X.iloc[:1]
        for col,val in [('tenure',999),('tenure',1.5),('tenure',-1),('MonthlyCharges',float('inf')),('MonthlyCharges','abc'),('MonthlyCharges',-1),('TotalCharges',np.nan),('Contract','Onbekend'),('PhoneService',np.nan)]:
            with self.subTest(col=col,val=val):
                with self.assertRaises(ValueError): score(df.assign(**{col:val}),self.artifact)
        with self.assertRaises(ValueError): score(df.assign(PhoneService='Yes',MultipleLines='No phone service'),self.artifact)
        with self.assertRaises(ValueError): score(self.X.iloc[:2].assign(customerID=['x','x']),self.artifact)
        with self.assertRaises(ValueError): score(df.assign(customerID=''),self.artifact)
        with self.assertRaises(ValueError): score(pd.DataFrame(np.nan,index=df.index,columns=df.columns),self.artifact)
        with self.assertRaises(ValueError): score(df.iloc[:0],self.artifact)
    def test_nulregel(self):
        df=self.X.loc[self.X.tenure.eq(0)].iloc[:1]
        self.assertAlmostEqual(score(df.assign(TotalCharges=np.nan),self.artifact).risicoscore.iloc[0],
                               score(df.assign(TotalCharges=0),self.artifact).risicoscore.iloc[0])

class TestWerkelijkRF(unittest.TestCase):
    def test_rf_artifact(self):
        root=Path(__file__).resolve().parents[1]
        if not (root/'verdieping/model.joblib').exists():
            self.skipTest('Eerst python churn_verdieping.py uitvoeren')
        self.assertTrue(run_consistent(root),'Runmanifest of model/CSV hashes komen niet overeen')
        from sklearn.model_selection import train_test_split
        X,y=load_data()
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
        artifact=joblib.load(root/'verdieping/model.joblib')
        self.assertEqual(artifact['model_naam'],'Random Forest')
        r=score(Xte,artifact)
        d=decision(yte,r.risicoscore,artifact['threshold'])
        saved=pd.read_csv(root/'verdieping/test.csv').iloc[0]
        for col in ['TP','FP','FN','TN','recall','precision','f1','netto_per_1000']:
            self.assertAlmostEqual(d[col],saved[col])
        self.assertEqual(len(set(Xtr.index)&set(Xte.index)),0)

if __name__=='__main__': unittest.main()
