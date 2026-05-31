import os
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

from sklearn.model_selection import train_test_split, learning_curve, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import (
    accuracy_score, confusion_matrix, roc_curve,
    precision_recall_curve, f1_score, roc_auc_score,
    precision_score, recall_score
)

os.makedirs("models", exist_ok=True)

df = pd.read_csv("transaction_dataset.csv")


df = df.drop_duplicates()
df = df.dropna()

columns_to_drop = ['Index', 'Address']
for col in columns_to_drop:
    if col in df.columns:
        df = df.drop(col, axis=1)

label_encoders = {}
for col in df.columns:
    if df[col].dtype == 'object' or df[col].dtype == 'string':
        if col != 'FLAG':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le


if 'FLAG' in df.columns:
    plt.figure(figsize=(6, 4))
    sns.countplot(x='FLAG', data=df, hue='FLAG', palette="Set1", legend=False)
    plt.title("Distribution des Classes (0: Normal vs 1: Attaque)")
    plt.tight_layout()
    plt.show()

plt.figure(figsize=(12, 10))
sns.heatmap(df.corr(), cmap='coolwarm', annot=False, fmt=".2f")
plt.title("Matrice de Correlation", fontsize=14, pad=15)
plt.tight_layout()
plt.show()

df.iloc[:, :15].hist(figsize=(14, 12), bins=20)
plt.suptitle("Histogrammes des 15 Premieres Variables", y=1, fontsize=16)
plt.tight_layout()
plt.show()

if 'FLAG' not in df.columns:
    raise KeyError("La colonne cible 'FLAG' est introuvable dans le dataset !")

X = df.drop('FLAG', axis=1)
y = df['FLAG']
ratio = float(len(y) - sum(y)) / sum(y)

print("⏳ [4/8] Division des donnees...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


models = {
    "Regression Logistique": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(scale_pos_weight=ratio, eval_metric='logloss', random_state=42)
}

comparison_results = []
trained_pipelines = {}
roc_data = {}
pr_data = {}

for name, model in models.items():
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', model)
    ])
    
    pipeline.fit(X_train, y_train)
    trained_pipelines[name] = pipeline
    
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec_1 = precision_score(y_test, y_pred, pos_label=1)
    rec_1 = recall_score(y_test, y_pred, pos_label=1)
    f1_1 = f1_score(y_test, y_pred, pos_label=1)
    auc_score = roc_auc_score(y_test, y_prob)
    
    comparison_results.append({
        "Algorithme": name, 
        "Precision (Classe 1)": round(prec_1, 2),
        "Rappel (Classe 1)": round(rec_1, 2),
        "F1-Score (Classe 1)": round(f1_1, 2),
        "Accuracy Globale": round(acc, 2), 
        "AUC-ROC": round(auc_score, 2)
    })
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc_score)
    
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_data[name] = (recall, precision)


res_df = pd.DataFrame(comparison_results)
print("\n" + "="*85)
print(" RAPPORT DE CLASSIFICATION SYNTHETIQUE (FUSIONNE - CLASSE 1 / ATTAQUES) :")
print("="*85)
print(res_df.to_string(index=False))
print("="*85 + "\n")

plt.figure(figsize=(10, 8))
for name, data in roc_data.items():
    plt.plot(data[0], data[1], label=f"{name} (AUC = {data[2]:.2f})")
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)

plt.xlabel('Taux de Faux Positifs (FPR)')
plt.ylabel('Taux de Vrais Positifs (TPR)')
plt.title('Comparaison des Courbes ROC')
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 8))
for name, data in pr_data.items():
    plt.plot(data[0], data[1], label=f"{name}")
plt.xlabel('Rappel (Recall)')
plt.ylabel('Precision')
plt.title('Comparaison des Courbes Precision-Rappel')
plt.legend()
plt.tight_layout()
plt.show()


res_melted = pd.melt(res_df, id_vars="Algorithme", var_name="Metrique", value_name="Score")
plt.figure(figsize=(10, 6))
sns.barplot(x="Algorithme", y="Score", hue="Metrique", data=res_melted, palette="Set2")
plt.ylim(0, 1.1)
plt.title("Comparaison des Metriques entre les 3 Modeles")
plt.ylabel("Score")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()


best_model_name = "Random Forest"
best_pipeline = trained_pipelines[best_model_name]
best_classifier = best_pipeline.named_steps['classifier']

y_pred_best = best_pipeline.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Attaque'], yticklabels=['Normal', 'Attaque'])
plt.title(f"Matrice de Confusion - {best_model_name}")
plt.ylabel('Categorie Reelle')
plt.xlabel('Categorie Predite')
plt.tight_layout()
plt.show()

if hasattr(best_classifier, 'feature_importances_'):
    importances = best_classifier.feature_importances_
    features = X.columns
    feat_df = pd.DataFrame({'Variable': features, 'Importance': importances}).sort_values(by='Importance', ascending=False).head(15)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Variable', data=feat_df, hue='Variable', palette="viridis", legend=False)
    plt.title(f"Importance des 15 Variables Principales - {best_model_name}")
    plt.tight_layout()
    plt.show()


plt.figure(figsize=(20, 10))
plot_tree(best_classifier.estimators_[0], 
          feature_names=X.columns, 
          class_names=['Legitime (0)', 'Attaque (1)'], 
          max_depth=3, filled=True, rounded=True, fontsize=10)
plt.title("Visualisation des branches d'un Arbre de Decision (Random Forest)", fontsize=16, y=1.02)
plt.tight_layout()
plt.show()

log_classifier = trained_pipelines["Regression Logistique"].named_steps['classifier']
coefficients = log_classifier.coef_[0]
feature_importance_log = pd.Series(coefficients, index=X.columns).sort_values()

plt.figure(figsize=(12, 6))
feature_importance_log.plot(kind='barh', color='skyblue')
plt.title("Importance et Signification des Caracteristiques - Regression Logistique", fontsize=14)
plt.xlabel("Poids du Coefficient", fontsize=12)
plt.ylabel("Variables (Features)", fontsize=12)
plt.axvline(x=0, color='red', linestyle='--', linewidth=0.8)
plt.tight_layout()
plt.show()


cv_strat = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

train_sizes_param = np.linspace(0.2, 1.0, 4)

train_sizes, train_scores, test_scores = learning_curve(
    best_pipeline, X, y, cv=cv_strat,
    train_sizes=train_sizes_param,
    scoring='f1',
    n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
test_mean = test_scores.mean(axis=1)

plt.figure(figsize=(8, 5))
plt.plot(train_sizes, train_mean, 'o-', color="r", linewidth=2.5, markersize=6, label="Score d'Entrainement (F1)")
plt.plot(train_sizes, test_mean, 's-', color="g", linewidth=2.5, markersize=6, label="Score de Validation Croisee (F1)")
plt.xlabel("Exemples d'Entrainement (Taille des donnees)")
plt.ylabel("F1-Score")
plt.title(f"Courbe d'Apprentissage Continue - {best_model_name}")
plt.legend(loc="best")
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

model_filename = "models/reentrancy_best_pipeline.pkl"
joblib.dump(best_pipeline, model_filename)
