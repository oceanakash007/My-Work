"""Part 2 proposed method — run one CV repeat at a time (keeps each call short)."""
import sys, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from xgboost import XGBClassifier

RS = 42
rep = int(sys.argv[1])

df = pd.read_csv('heart_cleveland_303.csv').drop_duplicates().reset_index(drop=True)
X = df.drop(columns=['target']); y = df['target'].values

def mi(Xa, ya):
    return mutual_info_classif(Xa, ya, random_state=RS)

def proposed():
    bases = [
        ('lr', LogisticRegression(max_iter=1000, C=0.5, random_state=RS)),
        ('rf', CalibratedClassifierCV(
            RandomForestClassifier(n_estimators=100, min_samples_leaf=3,
                                   random_state=RS, n_jobs=1),
            cv=3, method='sigmoid')),
        ('xgb', CalibratedClassifierCV(
            XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                          eval_metric='logloss', random_state=RS,
                          verbosity=0, n_jobs=1),
            cv=3, method='sigmoid')),
        ('nb', GaussianNB()),
    ]
    st = StackingClassifier(
        estimators=bases,
        final_estimator=LogisticRegression(max_iter=1000, random_state=RS),
        cv=StratifiedKFold(5, shuffle=True, random_state=RS),
        stack_method='predict_proba', n_jobs=-1)
    return Pipeline([('imp', SimpleImputer(strategy='median')),
                     ('sc', StandardScaler()),
                     ('fs', SelectKBest(mi, k=10)),
                     ('stack', st)])

rows = []
t0 = time.time()
for tr, te in StratifiedKFold(10, shuffle=True, random_state=RS + rep).split(X, y):
    m = proposed(); m.fit(X.iloc[tr], y[tr])
    yp = m.predict(X.iloc[te]); ys = m.predict_proba(X.iloc[te])[:, 1]
    rows.append({'acc': accuracy_score(y[te], yp),
                 'prec': precision_score(y[te], yp, zero_division=0),
                 'rec': recall_score(y[te], yp, zero_division=0),
                 'f1': f1_score(y[te], yp, zero_division=0),
                 'auc': roc_auc_score(y[te], ys)})
print(f'rep {rep}: {len(rows)} folds in {time.time()-t0:.1f}s  '
      f'acc={np.mean([r["acc"] for r in rows]):.4f}')
json.dump(rows, open(f'prop_rep{rep}.json', 'w'))
