import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

RANDOM_STATE = 42
CLASS_COLORS = ['#66c2a5', '#fc8d62', '#8da0cb']

# ── Load Dataset ───────────────────────────────────────────────────────────────
_wine = load_wine()
df = pd.DataFrame(_wine.data, columns=_wine.feature_names)
df['target'] = _wine.target
df['classe'] = df['target'].map({i: str(_wine.target_names[i]) for i in range(3)})

features = list(_wine.feature_names)
class_names = [str(c) for c in _wine.target_names]

dataset_info = {
    'n_samples': int(_wine.data.shape[0]),
    'n_features': int(_wine.data.shape[1]),
    'classes': class_names,
    'features': features,
    'has_nulls': bool(df.isnull().sum().sum() > 0),
    'descricao': (
        'Dataset clássico da UCI / Scikit-Learn derivado de análises químicas '
        'de vinhos produzidos na mesma região da Itália por três cultivares distintos.'
    ),
}

# ── Class Balance ──────────────────────────────────────────────────────────────
_counts = df['classe'].value_counts()
class_balance = {
    'labels': list(_counts.index),
    'values': [int(v) for v in _counts.values],
    'percentages': [float(p) for p in df['classe'].value_counts(normalize=True).mul(100).round(1).values],
}

# ── Outliers via IQR ───────────────────────────────────────────────────────────
outliers = {}
for col in features:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    n = int(((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum())
    if n > 0:
        outliers[col] = n

# ── Correlation Matrix ─────────────────────────────────────────────────────────
corr_matrix = df[features].corr().round(3)

# ── Descriptive Stats ──────────────────────────────────────────────────────────
desc_stats = df[features].describe().T.round(3)
desc_stats.columns = ['count', 'mean', 'std', 'min', 'q25', 'median', 'q75', 'max']

stats_by_class_raw = df.groupby('classe')[features].mean().round(3).T

# Convert to serializable format
stats_by_class = {}
for feat in features:
    stats_by_class[feat] = {cls: float(stats_by_class_raw.loc[feat, cls]) for cls in class_names}

desc_stats_dict = {
    feat: {col: float(desc_stats.loc[feat, col]) for col in desc_stats.columns}
    for feat in features
}

# ── Preprocessing ──────────────────────────────────────────────────────────────
X = df[features].values
y = df['target'].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

preproc_comparison = [
    {
        'feature': features[i],
        'mean_orig': float(round(X[:, i].mean(), 4)),
        'std_orig': float(round(X[:, i].std(), 4)),
        'mean_scaled': float(round(X_scaled[:, i].mean(), 4)),
        'std_scaled': float(round(X_scaled[:, i].std(), 4)),
    }
    for i in range(3)
]

# ── Train/Test Split ───────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

_train_dist_raw = {k: int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
_test_dist_raw = {k: int(v) for k, v in zip(*np.unique(y_test, return_counts=True))}

split_info = {
    'total': len(y),
    'train': len(y_train),
    'test': len(y_test),
    'train_pct': round(len(y_train) / len(y) * 100, 1),
    'test_pct': round(len(y_test) / len(y) * 100, 1),
    'train_dist': {class_names[k]: v for k, v in _train_dist_raw.items()},
    'test_dist': {class_names[k]: v for k, v in _test_dist_raw.items()},
}

# ── Train Models ───────────────────────────────────────────────────────────────
_model_defs = {
    'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=5),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    'SVM (RBF)': SVC(kernel='rbf', C=1.0, gamma='scale', random_state=RANDOM_STATE),
}

_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
model_results = {}

for name, model in _model_defs.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=_cv, scoring='accuracy')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)

    model_results[name] = {
        'model': model,
        'y_pred': y_pred.tolist(),
        'accuracy': float(round(accuracy_score(y_test, y_pred), 4)),
        'precision': float(round(precision_score(y_test, y_pred, average='weighted'), 4)),
        'recall': float(round(recall_score(y_test, y_pred, average='weighted'), 4)),
        'f1': float(round(f1_score(y_test, y_pred, average='weighted'), 4)),
        'cv_mean': float(round(cv_scores.mean(), 4)),
        'cv_std': float(round(cv_scores.std(), 4)),
        'cv_scores': [float(s) for s in cv_scores.tolist()],
        'confusion_matrix': [[int(v) for v in row] for row in cm.tolist()],
        'report': report,
        'justification': {
            'KNN (k=5)': 'Baseado em distância — beneficia-se da padronização.',
            'Decision Tree': 'Alta interpretabilidade, fácil visualização.',
            'Random Forest': 'Ensemble robusto, lida bem com correlações.',
            'SVM (RBF)': 'Poderoso para fronteiras não-lineares padronizados.',
        }.get(name, ''),
    }

# Feature importances (Random Forest)
_rf_model = model_results['Random Forest']['model']
feature_importances = sorted(
    [(feat, float(imp)) for feat, imp in zip(features, _rf_model.feature_importances_)],
    key=lambda x: x[1]
)

best_model_name = max(model_results, key=lambda k: model_results[k]['accuracy'])
best_model_acc = model_results[best_model_name]['accuracy']

# ── Feature Stats for Predictor ────────────────────────────────────────────────
feature_stats = {
    feat: {
        'min': float(round(df[feat].min(), 3)),
        'max': float(round(df[feat].max(), 3)),
        'mean': float(round(df[feat].mean(), 3)),
        'std': float(round(df[feat].std(), 3)),
        'safe_name': feat.replace('/', '_').replace(' ', '_'),
    }
    for feat in features
}

# ── Predict Function ───────────────────────────────────────────────────────────
def predict(input_values: list) -> dict:
    arr = np.array([input_values])
    arr_scaled = scaler.transform(arr)
    preds = {}
    for name, r in model_results.items():
        m = r['model']
        pred_class = int(m.predict(arr_scaled)[0])
        proba = None
        if hasattr(m, 'predict_proba'):
            proba = [round(float(p), 4) for p in m.predict_proba(arr_scaled)[0]]
        preds[name] = {
            'class_id': pred_class,
            'class_name': class_names[pred_class],
            'probabilities': proba,
            'color': CLASS_COLORS[pred_class],
        }
    votes = [v['class_name'] for v in preds.values()]
    majority = max(set(votes), key=votes.count)
    preds['_majority'] = majority
    return preds
