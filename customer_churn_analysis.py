
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

df = pd.read_csv('churn.csv')
# quick EDA
print(df.shape)
print(df.isna().sum().sort_values(),'\n')
# simple feature example: convert categorical to dummies
df = pd.get_dummies(df, drop_first=True)
# target this example assumes column 'Churn' exists
y = df['Churn_Yes'] if 'Churn_Yes' in df.columns else df['Churn']
X = df.drop(columns=[c for c in ['Churn','Churn_Yes'] if c in df.columns])
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train.fillna(0), y_train)
pred = model.predict(X_test.fillna(0))
print(classification_report(y_test, pred))
print('AUC:', roc_auc_score(y_test, model.predict_proba(X_test.fillna(0))[:,1]))

# save feature importance-ish
coef = pd.Series(model.coef_[0], index=X.columns).sort_values(ascending=False)
coef.head(10).to_csv('outputs/top_features.csv')
