import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import pandas as pd, numpy as np, joblib, nbformat
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.base import clone
from churn_verdieping import load_data
from business_analyse import run_consistent
from math import isclose
def eq(a,b): assert isclose(a,b,rel_tol=1e-10,abs_tol=1e-9),(a,b)
raw=pd.read_csv('data/Telco-Customer-Churn.csv')
assert raw.shape==(7043,21) and raw.customerID.nunique()==7043 and not raw.duplicated().any()
assert (raw.Churn=='Yes').sum()==1869 and raw.TotalCharges.str.strip().eq('').sum()==11
X,y=load_data(); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
assert len(Xtr)==5634 and len(Xte)==1409 and ytr.sum()==1495 and yte.sum()==374
assert set(raw.loc[Xtr.index,'customerID']).isdisjoint(raw.loc[Xte.index,'customerID'])
a=joblib.load('verdieping/model.joblib'); cols=a['features']; assert len(cols)==15 and not set(['Churn','customerID','SeniorCitizen','gender','Dependents','Partner']) & set(cols)
assert a['threshold']==.26 and run_consistent(Path.cwd())
p=a['pipeline'].predict_proba(Xte[cols])[:,1]
q=yte.to_numpy().astype(bool); sel=p>=.26
tp,fp,fn,tn=(int(z.sum()) for z in [q&sel,~q&sel,q&~sel,~q&~sel])
assert (tp,fp,fn,tn)==(304,288,70,747)
T=pd.read_csv('verdieping/test.csv').iloc[0]
n=len(q); k=tp+fp; value=64.76*12
eq(T.AP,average_precision_score(q,p));eq(T.ROC_AUC,roc_auc_score(q,p));eq(T.Brier,np.mean((p-q)**2))
for field, expected in [('recall',tp/(tp+fn)),('precision',tp/k),('f1',2*tp/(2*tp+fp+fn)),('FPR',fp/(fp+tn)),('netto_per_1000',(tp*.25*value-k*50)*1000/n)]:eq(T[field],expected)
print('Dataset, split, features, manifest, RF metrics independently checked.')
B=pd.read_csv('verdieping/baselines.csv')
for _,r in B.iterrows():
    eq(r.TP+r.FN,374);eq(r.FP+r.TN,1035);eq(r.TP+r.FP,r.contacten)
    eq(r.recall,r.TP/374);eq(r.contactratio,r.contacten/n)
    if r.contacten: eq(r.precision,r.TP/r.contacten)
    else: assert np.isnan(r.precision)
    eq(r.netto_per_1000,1000/n*(r.TP*0.25*value-r.contacten*50))
    if 'gelijk budget' in r.strategie: eq(r.contacten,k)
rnd=B[B.type=='theoretische verwachting'].iloc[0];eq(rnd.TP,374*k/n)
m=Xte.Contract.eq('Month-to-month').to_numpy()
assert int((m&q).sum())==329 and m.sum()==773
F=pd.read_csv('verdieping/fairness.csv')
for _,r in F.iterrows():
    m=Xte[r.kenmerk].eq(r.groep).to_numpy()
    eq(r.n,m.sum());eq(r.FPR,(m&~q&sel).sum()/(m&~q).sum())
    eq(r.recall,(m&q&sel).sum()/(m&q).sum())
    eq(r.TP+r.FP,(m&sel).sum())
print('13 baseline rows, equal budgets, random expectation, month contracts and group counts checked.')
M=pd.read_csv('verdieping/marges.csv'); D=pd.read_csv('verdieping/drempelstabiliteit.csv')
R=pd.read_csv('verdieping/break_even.csv').iloc[0]
eq(R.break_even_retentie,50*k/(tp*value));eq(R.break_even_marge,50*k/(tp*.25*value));eq(R.theoretische_drempel,50/(.25*value))
for _,r in M.iterrows():
    eq(r.vaste_bate,(tp*.25*value*r.marge-k*50)*1000/n)
    s=p>=r.alternatieve_drempel
    eq(s.sum(),r.alternatieve_contacten);eq(r.alternatieve_bate,((s&q).sum()*.25*value*r.marge-s.sum()*50)*1000/n)
print('All margins and break-even figures independently recomputed.')
# Refit the selected model on the original five train folds to get independent score vector.
oof=cross_val_predict(clone(a['pipeline']),Xtr[cols],ytr,cv=StratifiedKFold(5,shuffle=True,random_state=42),method='predict_proba',n_jobs=1)[:,1]
Y=ytr.to_numpy().astype(bool)
for _,r in D.iterrows():
    # CSV deserialization can move an exact boundary by a floating-point ULP:
    # select the original grid value, not the textual display rounding.
    t=min(np.r_[0,np.arange(.01,1,.01),1.01],key=lambda v:abs(v-r.drempel))
    s=oof>=t
    eq(r.TP,(Y&s).sum());eq(r.FP,(~Y&s).sum());eq(r.netto_per_1000,1000/len(Y)*((Y&s).sum()*.25*value-s.sum()*50))
for _,r in M.iterrows():
    grid=np.r_[0,np.arange(.01,1,.01),1.01]
    independently_selected=max(grid,key=lambda t: ((Y&(oof>=t)).sum()*.25*value*r.marge-(oof>=t).sum()*50))
    eq(r.alternatieve_drempel,independently_selected)
eq(D.loc[D.netto_per_1000.idxmax(),'drempel'],.26)
print('101 OOF threshold rows and all 5 OOF margin thresholds recomputed from fresh folds.')
nb=nbformat.read('eindproef.ipynb',as_version=4);nbformat.validate(nb)
cells=[c for c in nb.cells if c.cell_type=='code']
assert len(cells)==21 and [c.execution_count for c in cells]==list(range(1,22)) and not any(o.output_type=='error' for c in cells for o in c.outputs)
assert sum('image/png' in o.get('data',{}) for c in cells for o in c.outputs)==8
assert len(pd.read_csv('verdieping/validatie.csv'))==8 and len(pd.read_csv('verdieping/sensitiviteit.csv'))==27
print('Valid notebook: 21 executed cells, 8 charts, no error outputs; 8 models, 27 original scenarios.')
# Recompute EDA values and example customer scores from the dataset.
figures=[
    (raw.Contract, ['Month-to-month','One year','Two year'], [3875,1473,1695], [42.7,11.3,2.8]),
    (raw.PaymentMethod, ['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)'], [2365,1612,1544,1522], [45.3,19.1,16.7,15.2]),
    (raw.InternetService, ['Fiber optic','DSL','No'], [3096,2421,1526], [41.9,19.0,7.4]),
    (pd.cut(raw.tenure,[-1,12,24,48,72],labels=[0,1,2,3]), [0,1,2,3], [2186,1024,1594,2239], [47.4,28.7,20.4,9.5])]
for col, groups, counts, rates in figures:
    for group,count,rate in zip(groups,counts,rates):
        mask=col.eq(group); assert mask.sum()==count
        eq(round(100*(raw.loc[mask,'Churn']=='Yes').mean(),1),rate)
month=raw.Contract.eq('Month-to-month')
for mask,count,rate in [(month&raw.tenure.le(12),1994,51.4),(month&raw.tenure.gt(12),1881,33.5),(~month,3168,6.8)]:
    assert mask.sum()==count
    eq(round(100*(raw.loc[mask,'Churn']=='Yes').mean(),1),rate)
examples=pd.read_csv('verdieping/voorbeeldklanten.csv')
for _,r in examples.iterrows():
    i=Xte.index.get_loc(r.rij)
    eq(p[i],r.score)
    assert q[i]==r.werkelijk and sel[i]==r.contact
print('EDA counts and percentages and all 5 example scores/statuses verified.')
