import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Загрузка данных
df = pd.read_csv("parkinsons.data")

# Подготовка
X = df.drop(["name", "status"], axis=1)
y = df["status"]

# Разделение
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model = XGBClassifier(
    n_estimators=200,
    max_depth=2,
    learning_rate=0.1,
    subsample=0.7,
    colsample_bytree=0.7,
    reg_alpha=1,
    reg_lambda=2,
    random_state=42,
    eval_metric='logloss'
)

scores = cross_val_score(model, X, y, cv=skf)

# Обучение
model.fit(X_train, y_train)

# Предсказание
y_pred = model.predict(X_test)

# Оценка
accuracy = accuracy_score(y_test, y_pred)
scores = cross_val_score(model, X, y, cv=skf, scoring='roc_auc')
print("Средний ROC-AUC:", scores.mean())
print("Accuracy:", accuracy)
print("Accuracy по фолдам:", scores)
