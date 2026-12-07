"""Reproduceerbare retrospectieve analyse; interne, eerder gebruikte testsplit."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score, f1_score)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
import joblib
from business_analyse import aanvullingen, schrijf_manifest

SEED = 42
DEMO = ['gender', 'SeniorCitizen', 'Partner', 'Dependents']
NUM = ['tenure', 'MonthlyCharges', 'TotalCharges']
ROOT = Path(__file__).resolve().parent


def load_data(path=ROOT/'data/Telco-Customer-Churn.csv'):
    df = pd.read_csv(path)
    assert df.customerID.notna().all() and df.customerID.is_unique
    assert not df.duplicated().any()
    assert set(df.Churn) == {'Yes', 'No'}
    assert set(df.SeniorCitizen) <= {0, 1}
    assert df.tenure.between(0, 72).all()
    assert df.MonthlyCharges.ge(0).all()
    raw = df.TotalCharges.astype(str).str.strip()
    df['TotalCharges'] = pd.to_numeric(raw, errors='coerce')
    missing = df.TotalCharges.isna()
    assert raw[missing].eq('').all() and df.loc[missing, 'tenure'].eq(0).all()
    assert df.TotalCharges.dropna().ge(0).all()
    assert df.drop(columns='TotalCharges').notna().all().all()
    for col in ('Contract', 'InternetService', 'PaymentMethod'):
        assert df[col].nunique() == {'Contract':3, 'InternetService':3, 'PaymentMethod':4}[col]
    # Nul is inhoudelijk plausibel: nog geen facturatie. Voor andere data niet blind toepassen.
    df.loc[missing, 'TotalCharges'] = 0.0
    df['SeniorCitizen'] = df.SeniorCitizen.map({0:'Nee', 1:'Ja'})
    return df.drop(columns=['customerID','Churn']), df.Churn.map({'Yes':1,'No':0})


def pipeline(name, X):
    num = [c for c in NUM if c in X]
    cat = [c for c in X if c not in num]
    prep = ColumnTransformer([
        ('num', Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),
        ('cat', Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cat)])
    if name == 'Logistic Regression':
        clf = LogisticRegression(max_iter=1000,random_state=SEED)
    elif name == 'Random Forest':
        clf = RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=5,random_state=SEED,n_jobs=1)
    else:
        raise ValueError(f'Onbekend model: {name}')
    return Pipeline([('prep',prep),('clf',clf)])


def decision(y, p, threshold, value=777.12, retention=.25, cost=50):
    pred = np.asarray(p)>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(TP=int(tp),FP=int(fp),FN=int(fn),TN=int(tn),recall=recall_score(y,pred,zero_division=0),precision=precision_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),FPR=fp/(fp+tn) if fp+tn else np.nan,netto_per_1000=(tp*retention*value-(tp+fp)*cost)*1000/len(y))


def choose(y,p,**kwargs):
    # Inclusief niemand en iedereen bellen.
    candidates=np.r_[0,np.arange(.01,1,.01),1.01]
    return max(((float(t),decision(y,p,t,**kwargs)) for t in candidates),key=lambda x:x[1]['netto_per_1000'])


def run():
    X,y=load_data(); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    # OOF-kansen per buitenste fold; alleen hyperparametertuning is genest.
    # Dezelfde OOF-labels kiezen model en drempel: de maximale bate is optimistisch.
    outer=StratifiedKFold(5,shuffle=True,random_state=SEED)
    inner=StratifiedKFold(3,shuffle=True,random_state=SEED+1)
    grids={'Logistic Regression':{'clf__C':[.1,1,10]},'Random Forest':{'clf__max_depth':[6,8,12],'clf__min_samples_leaf':[5,10]}}
    candidates={}; rows=[]
    for name in grids:
        for use_demo in (True,False):
            cols=list(Xtr.columns if use_demo else Xtr.drop(columns=DEMO).columns)
            for tuned in (False,True):
                key=(name,use_demo,tuned)
                base=pipeline(name,Xtr[cols])
                estimator=GridSearchCV(base,grids[name],cv=inner,scoring='average_precision',n_jobs=1) if tuned else base
                p=cross_val_predict(estimator,Xtr[cols],ytr,cv=outer,method='predict_proba',n_jobs=2)[:,1]
                threshold,metrics=choose(ytr,p)
                candidates[key]=(estimator,cols,p,threshold)
                rows.append(dict(model=name,demografie=use_demo,tuning=tuned,drempel=threshold,AP=average_precision_score(ytr,p),ROC_AUC=roc_auc_score(ytr,p),Brier=brier_score_loss(ytr,p),**metrics))
    validation=pd.DataFrame(rows).sort_values('netto_per_1000',ascending=False)
    # Dataminimalisatie: selecteer uitsluitend onder modellen zonder demografie.
    best=validation.loc[~validation.demografie].iloc[0]
    key=(best.model,bool(best.demografie),bool(best.tuning))
    estimator,cols,p,threshold=candidates[key]
    model=clone(estimator).fit(Xtr[cols],ytr)
    proba=model.predict_proba(Xte[cols])[:,1]
    test=pd.DataFrame([dict(model=best.model,drempel=threshold,AP=average_precision_score(yte,proba),ROC_AUC=roc_auc_score(yte,proba),Brier=brier_score_loss(yte,proba),**decision(yte,proba,threshold))])
    groups=[]
    for feature in ['gender','SeniorCitizen']:
        for group in Xte[feature].unique():
            m=Xte[feature].eq(group).to_numpy(); groups.append(dict(kenmerk=feature,groep=group,n=int(m.sum()),**decision(yte.iloc[m],proba[m],threshold)))
    fairness=pd.DataFrame(groups)
    obs,pred=calibration_curve(yte,proba,n_bins=8,strategy='quantile')
    calibration=pd.DataFrame({'voorspeld':pred,'waargenomen':obs})
    sensitivity=[]
    for r in [.1,.25,.4]:
        for c in [25,50,75]:
            for months in [6,12,18]:
                kw=dict(value=64.76*months,retention=r,cost=c)
                t,_=choose(ytr,p,**kw)
                sensitivity.append(dict(retentie=r,kost=c,maanden=months,drempel=t,**decision(yte,proba,t,**kw),iedereen=1000*(yte.mean()*r*kw['value']-c)))
    sensitivity=pd.DataFrame(sensitivity)
    importance=permutation_importance(model,Xte[cols],yte,scoring='average_precision',n_repeats=5,random_state=SEED,n_jobs=2)
    importance=pd.DataFrame({'kenmerk':cols,'AP_daling':importance.importances_mean,'std':importance.importances_std}).sort_values('AP_daling',ascending=False)
    output=ROOT/'verdieping';output.mkdir(exist_ok=True)
    for name,table in [('validatie',validation),('test',test),('fairness',fairness),('kalibratie',calibration),('sensitiviteit',sensitivity),('permutation_importance',importance)]:
        table.to_csv(output/f'{name}.csv',index=False);print('\n',name,'\n',table.round(4).to_string(index=False))
    # Vijf bewust gekozen illustraties uit de interne, eerder gebruikte testsplit.
    # Deze klanten zijn niet gebruikt voor fit van het huidige model.
    z=Xte.assign(score=proba,werkelijk=yte,contact=proba>=threshold)
    examples=[]
    for name,mask in [('Sofie',(z.werkelijk==1)&z.contact),('Lotte',(z.werkelijk==0)&z.contact),('Bram',(z.werkelijk==1)&z.contact),('Koen',(z.werkelijk==1)&~z.contact),('Marc',(z.werkelijk==0)&~z.contact)]:
        q=z[mask & ~z.index.isin([r['rij'] for r in examples])].sort_values('score',ascending=name in ['Koen','Marc']).iloc[0]
        examples.append(dict(naam=name,rij=q.name,tenure=q.tenure,contract=q.Contract,internet=q.InternetService,score=q.score,werkelijk=q.werkelijk,contact=q.contact))
    pd.DataFrame(examples).to_csv(output/'voorbeeldklanten.csv',index=False)
    joblib.dump(dict(pipeline=model,threshold=threshold,features=cols,model_naam=best.model),output/'model.joblib')
    # Exploratieve analyses uitsluitend na selectie; veranderen model/drempel niet.
    extra = aanvullingen(Xtr,Xte,ytr,yte,outer,candidates,key,p,proba,threshold,choose,decision)
    for name,table in extra.items():
        table.to_csv(output/f'{name}.csv',index=False)
        print('\n',name,'\n',table.round(4).to_string(index=False))
    schrijf_manifest(ROOT,output,key,threshold,cols)
    return validation,test,fairness,calibration,sensitivity,importance

if __name__=='__main__':
    run()
