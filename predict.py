"""Retrospectieve demoscores, geen operationele churnvoorspeller."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

NUM = ['tenure','MonthlyCharges','TotalCharges']
SERVICES = ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']


def score(df, artifact):
    """Valideer het demo-domein; ontbrekende features niet stilzwijgend imputeren.

    Eén uitzondering: lege TotalCharges bij tenure=0 wordt 0, zoals bij training.
    customerID is optioneel en wordt uitsluitend als outputsleutel bewaard.
    """
    df = df.copy()
    cols = artifact['features']
    if df.empty:
        raise ValueError('Geen klantrecords')
    if not df.columns.is_unique:
        raise ValueError('Dubbele kolomnamen')
    missing = set(cols)-set(df.columns)
    if missing:
        raise ValueError(f'Ontbrekende kolommen: {sorted(missing)}')
    if 'customerID' in df:
        ids = df.customerID.astype('string').str.strip()
        if ids.isna().any() or ids.eq('').any() or ids.duplicated().any():
            raise ValueError('customerID moet ingevuld en uniek zijn')
    for col in NUM:
        if col in cols:
            raw = df[col].astype('string').str.strip()
            vals = pd.to_numeric(raw.mask(raw.eq('')),errors='coerce')
            invalid = raw.notna() & raw.ne('') & vals.isna()
            if invalid.any() or ((vals.notna()) & (~np.isfinite(vals) | vals.lt(0))).any():
                raise ValueError(f'Ongeldige waarde in {col}')
            df[col] = vals.astype(float)
    if 'tenure' in cols:
        t = df.tenure
        if t.isna().any() or (~t.between(0,72) | t.mod(1).ne(0)).any():
            raise ValueError('tenure: gehele maanden tussen 0 en 72 binnen dit demo-domein')
    if 'TotalCharges' in cols and 'tenure' in cols:
        df.loc[df.tenure.eq(0)&df.TotalCharges.isna(),'TotalCharges'] = 0.
    if 'SeniorCitizen' in cols:
        df['SeniorCitizen'] = df.SeniorCitizen.replace({0:'Nee',1:'Ja','0':'Nee','1':'Ja'})
    # Gebruik de categorieën van de gefitte trainingsencoder, niet testlabels.
    prep = artifact['pipeline'].named_steps['prep']
    cat_cols = next(c for name, _, c in prep.transformers_ if name == 'cat')
    if len(cat_cols):
        categories = prep.named_transformers_['cat'].named_steps['encode'].categories_
        for col, allowed in zip(cat_cols,categories):
            values = df[col].astype('string').str.strip()
            if values.isna().any() or not values.isin(allowed).all():
                raise ValueError(f'Ontbrekende of onbekende categorie in {col}')
            df[col] = values.astype(object)
    if df[cols].isna().any().any():
        missing = df[cols].columns[df[cols].isna().any()].tolist()
        raise ValueError(f'Ontbrekende waarden: {missing}; alleen lege TotalCharges bij tenure=0 toegestaan')
    if {'PhoneService','MultipleLines'} <= set(cols):
        if df.PhoneService.eq('No').ne(df.MultipleLines.eq('No phone service')).any():
            raise ValueError('Inconsistente PhoneService/MultipleLines')
    if 'InternetService' in cols:
        for col in SERVICES:
            if col in cols and df.InternetService.eq('No').ne(df[col].eq('No internet service')).any():
                raise ValueError(f'Inconsistente InternetService/{col}')
    p = artifact['pipeline'].predict_proba(df[cols])[:,1]
    out = pd.DataFrame({'risicoscore':p,'contactadvies':p>=artifact['threshold']},index=df.index)
    if 'customerID' in df:
        out.insert(0,'customerID',df.customerID)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv')
    ap.add_argument('--model',default=str(Path(__file__).resolve().parent/'verdieping/model.joblib'))
    ap.add_argument('--output',default='scores.csv')
    a=ap.parse_args()
    try:
        score(pd.read_csv(a.csv),joblib.load(a.model)).to_csv(a.output,index=False)
    except (ValueError, FileNotFoundError) as exc:
        ap.exit(2,f'Geen scores gegenereerd: {exc}\n')
