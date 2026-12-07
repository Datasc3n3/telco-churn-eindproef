"""Aanvullende, exploratieve businessanalyses. Geen terugkoppeling naar modelselectie."""
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import scipy
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

MAANDWAARDE = 64.76
MAANDEN = 12
RETENTIE = .25
KOST = 50
WAARDE = MAANDWAARDE * MAANDEN


def bate(tp, contacten, n, marge=1., retentie=RETENTIE, waarde=WAARDE, kost=KOST):
    """Incrementele scenariobate per 1.000 klanten t.o.v. niets doen."""
    if n <= 0 or not 0 <= tp <= contacten <= n:
        raise ValueError("Ongeldige klantenaantallen")
    if not 0 <= marge <= 1 or not 0 <= retentie <= 1 or waarde < 0 or kost < 0:
        raise ValueError("Ongeldige scenarioaannames")
    return (tp * retentie * waarde * marge - contacten * kost) * 1000 / n


def break_even(tp, contacten, waarde=WAARDE, retentie=RETENTIE, marge=1., kost=KOST):
    """Vereiste incrementele retentie resp. contributiemarge bij vaste bellijst.

    NaN indien geen contacten (niets doen) of geen positieve potentiële omzet.
    Waarden > 1 zijn onhaalbaar binnen het scenario.
    """
    if tp < 0 or contacten < tp or waarde < 0 or kost < 0 or not 0 <= retentie <= 1 or not 0 <= marge <= 1:
        raise ValueError("Ongeldige scenarioaannames")
    if not contacten:
        return np.nan, np.nan
    return (contacten * kost / (tp * waarde * marge) if tp * waarde * marge else np.nan,
            contacten * kost / (tp * waarde * retentie) if tp * waarde * retentie else np.nan)


def uitkomsten(y, selectie):
    y, selectie = np.asarray(y, dtype=bool), np.asarray(selectie, dtype=bool)
    if y.shape != selectie.shape or not len(y):
        raise ValueError("Uitkomsten en selectie moeten dezelfde niet-lege vorm hebben")
    tp = int((y & selectie).sum())
    fp = int((~y & selectie).sum())
    fn = int((y & ~selectie).sum())
    tn = int((~y & ~selectie).sum())
    return samenvatting(tp, fp, fn, tn)


def samenvatting(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    contacten = tp + fp
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, contacten=contacten,
                contactratio=contacten/n,
                recall=tp/(tp+fn) if tp+fn else np.nan,
                precision=tp/contacten if contacten else np.nan,
                netto_per_1000=bate(tp, contacten, n))


def random_verwachting(y, k):
    """Verwachte aantallen bij uniforme selectie zonder teruglegging (geen trekking)."""
    n, positief = len(y), int(np.sum(y))
    if not 0 <= k <= n or not n:
        raise ValueError("Ongeldig contactbudget")
    tp = k * positief / n
    fp = k - tp
    return samenvatting(tp, fp, positief-tp, n-positief-fp)


def segmenten(X):
    """Vooraf vastgelegde, eenvoudige segmentgrenzen (geen testgestuurde afleiding)."""
    return pd.DataFrame({
        'Contract': X.Contract,
        'tenure_segment': pd.cut(X.tenure, [-1, 12, 24, 48, 72]).astype(str),
        'maandfactuur_segment': pd.cut(X.MonthlyCharges, [-np.inf, 40, 80, np.inf]).astype(str),
    }, index=X.index)


def groepsscore(train, ytrain, nieuw, cols):
    """Empirische churnfractie per groep; onbekende groepen krijgen trainprevalentie."""
    train = train[cols].copy()
    train['target'] = np.asarray(ytrain)
    rates = train.groupby(cols, observed=True).target.mean()
    keys = nieuw[cols]
    lookup = pd.Index(keys.iloc[:,0]) if len(cols)==1 else pd.MultiIndex.from_frame(keys)
    return rates.reindex(lookup).fillna(float(np.mean(ytrain))).to_numpy()


def top_k(scores, index, k):
    """Zelfde contactbudget; hogere score eerst, oorspronkelijke rijindex bij ties."""
    scores, index = np.asarray(scores), np.asarray(index)
    if not 0 <= k <= len(scores):
        raise ValueError("Ongeldig contactbudget")
    gekozen = np.zeros(len(scores), dtype=bool)
    gekozen[np.lexsort((index, -scores))[:k]] = True
    return gekozen


def aanvullingen(Xtr, Xte, ytr, yte, outer, candidates, key, p, proba, threshold, choose, decision):
    """Alle nieuwe berekeningen na definitieve selectie; test alleen exploratief."""
    rf = decision(yte, proba, threshold)
    n = len(yte)
    k = rf['TP'] + rf['FP']
    be_ret, be_marge = break_even(rf['TP'], k)
    resultaten = {}
    resultaten['break_even'] = pd.DataFrame([dict(
        contacten=k, TP=rf['TP'], N=n, retentie=RETENTIE, marge=1.,
        break_even_retentie=be_ret, break_even_marge=be_marge,
        theoretische_drempel=KOST/(RETENTIE*WAARDE))])
    marges = []
    for m in [.3, .4, .5, .75, 1.]:
        t, _ = choose(ytr, p, value=WAARDE*m)
        andere = decision(yte, proba, t, value=WAARDE*m)
        marges.append(dict(marge=m, vaste_drempel=threshold, vaste_contacten=k,
                           vaste_bate=bate(rf['TP'], k, n, marge=m),
                           alternatieve_drempel=t,
                           alternatieve_contacten=andere['TP']+andere['FP'],
                           alternatieve_bate=andere['netto_per_1000']))
    resultaten['marges'] = pd.DataFrame(marges)
    grid = np.r_[0, np.arange(.01,1,.01),1.01]
    resultaten['drempelstabiliteit'] = pd.DataFrame([
        dict(drempel=float(t), **decision(ytr,p,t)) for t in grid])

    rows = []
    def add(naam, selectie, selectie_oof=None, scores=None, scores_oof=None, drempel=None, type_='waargenomen'):
        row = dict(strategie=naam, type=type_, drempel=drempel, **uitkomsten(yte, selectie))
        if selectie_oof is not None:
            row['OOF_bate'] = uitkomsten(ytr, selectie_oof)['netto_per_1000']
        if scores is not None:
            row.update(AP=average_precision_score(yte,scores), ROC_AUC=roc_auc_score(yte,scores),
                       Brier=brier_score_loss(yte,scores))
        if scores_oof is not None:
            row.update(OOF_AP=average_precision_score(ytr,scores_oof),
                       OOF_ROC_AUC=roc_auc_score(ytr,scores_oof))
        rows.append(row)
    add('Niemand', np.zeros(n,bool), np.zeros(len(ytr),bool))
    add('Iedereen', np.ones(n,bool), np.ones(len(ytr),bool))
    rows.append(dict(strategie='Willekeurig, gelijk budget', type='theoretische verwachting',
                     **random_verwachting(yte,k)))
    add('Alle maandcontracten', Xte.Contract.eq('Month-to-month'),
        Xtr.Contract.eq('Month-to-month'))
    tr, te = segmenten(Xtr), segmenten(Xte)
    for naam, cols in [('Contractscore',['Contract']),
                       ('Contract + klantduur',['Contract','tenure_segment']),
                       ('Contract + klantduur + maandfactuur',['Contract','tenure_segment','maandfactuur_segment'])]:
        oof = np.empty(len(tr))
        for a,b in outer.split(tr,ytr):
            oof[b] = groepsscore(tr.iloc[a],ytr.iloc[a],tr.iloc[b],cols)
        t,_ = choose(ytr,oof)
        s = groepsscore(tr,ytr,te,cols)
        add(naam,s>=t,oof>=t,s,oof,t)
        # Gelijk budget: k is de vastliggende omvang van de RF-referentielijst;
        # geen testlabel gebruikt voor volgorde of tie-break.
        add(naam+' (gelijk budget)',top_k(s,te.index,k),type_='waargenomen, gelijk budget')
    lr, cols, oof_lr, t_lr = candidates[('Logistic Regression',False,False)]
    lr = clone(lr).fit(Xtr[cols],ytr)
    ps_lr = lr.predict_proba(Xte[cols])[:,1]
    add('Logistic Regression',ps_lr>=t_lr,oof_lr>=t_lr,ps_lr,oof_lr,t_lr)
    add('Logistic Regression (gelijk budget)',top_k(ps_lr,Xte.index,k),type_='waargenomen, gelijk budget')
    add('Random Forest',proba>=threshold,p>=threshold,proba,p,threshold)
    resultaten['baselines'] = pd.DataFrame(rows)
    return resultaten


def sha256(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def schrijf_manifest(root, output, key, threshold, features):
    root, output = Path(root), Path(output)
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True,stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True,stderr=subprocess.DEVNULL).splitlines()
    except (OSError, subprocess.CalledProcessError):
        commit, status = None, None
    files = ['data/Telco-Customer-Churn.csv','churn_verdieping.py','business_analyse.py','requirements.txt']
    files += [str(q.relative_to(root)) for q in sorted(output.glob('*.csv'))]
    files += ['verdieping/model.joblib']
    manifest = {'schema':1,'referentie_git_HEAD':commit,'werkboom_bij_run':status,
                'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,
                'scikit-learn':sklearn.__version__,'scipy':scipy.__version__,'joblib':joblib.__version__,
                'seed':42,'model':list(key),'drempel':float(threshold),
                'features':list(features),'sha256':{name:sha256(root/name) for name in files}}
    (output/'run_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def run_consistent(root):
    """Controle vóór notebookanalyse: geen oude modelbinary met nieuwe tabellen."""
    root = Path(root)
    try:
        manifest = json.loads((root/'verdieping/run_manifest.json').read_text())
        return (manifest['schema']==1 and
                all((root/f).is_file() and sha256(root/f)==h for f,h in manifest['sha256'].items())
                and manifest['python']==platform.python_version()
                and manifest['scipy']==scipy.__version__
                and manifest['scikit-learn']==sklearn.__version__
                and manifest['pandas']==pd.__version__
                and manifest['numpy']==np.__version__
                and manifest['joblib']==joblib.__version__)
    except (OSError, KeyError, ValueError):
        return False
