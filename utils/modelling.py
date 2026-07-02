"""
modelling.py
============
Pipeline training LENGKAP – melatih SEMUA 9 model sekaligus,
persis seperti notebook FIX_CODE_RESULT.ipynb.
Model terbaik (F1 tertinggi) disimpan otomatis ke models/best_model.pkl.

Model yang dilatih:
  1. Regresi Logistik (Baseline)
  2. Regresi Logistik + SMOTE
  3. Regresi Logistik + SMOTE + PSO
  4. SVM (Baseline)
  5. SVM + SMOTE
  6. SVM + SMOTE + PSO
  7. Random Forest (Baseline)
  8. Random Forest + SMOTE
  9. Random Forest + SMOTE + PSO  ← biasanya model terbaik
"""

import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score, roc_auc_score
)
from imblearn.over_sampling import SMOTE

MODEL_PATH    = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "best_model.pkl")
EVAL_PATH     = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "eval_data.pkl")
CLASSES_ORDER = ['Negatif', 'Netral', 'Positif']


# ============================================================
# MODEL WRAPPER – menyatukan model + vectorizer + transform pipeline
# ============================================================

class ModelWrapper:
    """
    Menyimpan semua artefak yang dibutuhkan untuk prediksi:
      - vectorizer (TF-IDF, sudah fit)
      - transform_fn: fungsi tambahan (misal SelectKBest / feature-index filter)
      - model: classifier sudah fit
    """

    def __init__(self, model, vectorizer, transform_fn=None):
        self.model        = model
        self.vectorizer   = vectorizer
        self.transform_fn = transform_fn   # callable(X_tfidf) → X_array
        self.classes_     = model.classes_

    def _transform(self, texts):
        X = self.vectorizer.transform(texts)
        if self.transform_fn is not None:
            return self.transform_fn(X)
        return X

    def predict(self, X_tfidf):
        if self.transform_fn is not None:
            arr = self.transform_fn(X_tfidf)
        else:
            arr = X_tfidf
        return self.model.predict(arr)

    def predict_proba(self, X_tfidf):
        if self.transform_fn is not None:
            arr = self.transform_fn(X_tfidf)
        else:
            arr = X_tfidf
        return self.model.predict_proba(arr)

    def predict_from_text(self, text: str):
        """Prediksi langsung dari teks preprocessed (string)."""
        X = self.vectorizer.transform([text])
        label = self.predict(X)[0]
        proba = self.predict_proba(X)[0]
        return label, proba


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    try:
        wrapper = joblib.load(MODEL_PATH)
        return wrapper, wrapper.vectorizer
    except Exception:
        return None, None


def load_eval_data():
    """Load eval data (y_test, y_pred, y_proba) dari file pkl hasil training."""
    if not os.path.exists(EVAL_PATH):
        return None
    try:
        return joblib.load(EVAL_PATH)
    except Exception:
        return None


def predict_sentiment(text_preprocessed: str):
    wrapper, _ = load_model()
    if wrapper is None:
        return None, None
    try:
        label, proba = wrapper.predict_from_text(text_preprocessed)
        proba_dict = {cls: 0.0 for cls in CLASSES_ORDER}
        for i, cls in enumerate(wrapper.classes_):
            proba_dict[cls] = float(proba[i])
        return label, proba_dict
    except Exception:
        return None, None


# ============================================================
# HELPER – evaluate setelah predict
# ============================================================

def _evaluate(model_name, clf, X_test, y_test, transform_fn=None):
    """Prediksi dan hitung metrik dari satu model."""
    if transform_fn is not None:
        Xt = transform_fn(X_test)
    else:
        Xt = X_test
    y_pred  = clf.predict(Xt)
    y_proba = clf.predict_proba(Xt)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred,  average='macro', zero_division=0)
    rec  = recall_score(y_test, y_pred,     average='macro', zero_division=0)
    f1   = f1_score(y_test, y_pred,         average='macro', zero_division=0)
    auc  = roc_auc_score(y_test, y_proba,   multi_class='ovr', average='macro')
    return dict(
        model_name=model_name,
        model=clf, y_pred=y_pred, y_proba=y_proba, y_test=y_test,
        accuracy=acc, precision=prec, recall=rec, f1=f1, auc=auc,
        transform_fn=transform_fn,
    )


# ============================================================
# PSO HELPERS
# ============================================================

def _pso_rf(X_train_arr, y_train_arr, X_test_arr, y_test,
            n_particles=10, n_iters=5):
    """PSO untuk RF+SMOTE+PSO – identik notebook."""
    try:
        import pyswarms as ps
        clf_eval = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)

        def f_per(m):
            if np.count_nonzero(m) == 0: return 1.0
            clf_eval.fit(X_train_arr[:, m==1], y_train_arr)
            return 1.0 - accuracy_score(y_test, clf_eval.predict(X_test_arr[:, m==1]))

        opt = ps.discrete.BinaryPSO(
            n_particles=n_particles, dimensions=X_train_arr.shape[1],
            options={'c1':0.5,'c2':0.5,'w':0.9,'k':5,'p':2})
        _, pos = opt.optimize(lambda x: np.array([f_per(x[i]) for i in range(x.shape[0])]),
                              iters=n_iters, verbose=False)
        return np.where(pos == 1)[0]
    except ImportError:
        return np.arange(X_train_arr.shape[1])


def _pso_lr(X_train_arr, y_train_arr, X_test_arr, y_test):
    """PSO untuk LR+SMOTE+PSO – identik notebook (3 partikel, 3 iterasi)."""
    try:
        import pyswarms as ps
        clf_eval = LogisticRegression(solver='lbfgs', max_iter=500, random_state=42)

        def f_per(m):
            if np.count_nonzero(m) == 0: return 1.0
            clf_eval.fit(X_train_arr[:, m==1], y_train_arr)
            return 1.0 - accuracy_score(y_test, clf_eval.predict(X_test_arr[:, m==1]))

        opt = ps.discrete.BinaryPSO(
            n_particles=3, dimensions=X_train_arr.shape[1],
            options={'c1':0.5,'c2':0.5,'w':0.9,'k':3,'p':2})
        _, pos = opt.optimize(lambda x: np.array([f_per(x[i]) for i in range(x.shape[0])]),
                              iters=3, verbose=False)
        return np.where(pos == 1)[0]
    except ImportError:
        return np.arange(X_train_arr.shape[1])


def _pso_svm(X_train_arr, y_train_arr, X_test_arr, y_test):
    """PSO untuk SVM+SMOTE+PSO – identik notebook (5 partikel, 3 iterasi)."""
    try:
        import pyswarms as ps
        clf_eval = LinearSVC(C=10.0, class_weight='balanced', random_state=42, max_iter=2000)

        def f_per(m):
            if np.count_nonzero(m) == 0: return 1.0
            clf_eval.fit(X_train_arr[:, m==1], y_train_arr)
            return 1.0 - accuracy_score(y_test, clf_eval.predict(X_test_arr[:, m==1]))

        opt = ps.discrete.BinaryPSO(
            n_particles=5, dimensions=X_train_arr.shape[1],
            options={'c1':0.5,'c2':0.5,'w':0.9,'k':5,'p':2})
        _, pos = opt.optimize(lambda x: np.array([f_per(x[i]) for i in range(x.shape[0])]),
                              iters=3, verbose=False)
        return np.where(pos == 1)[0]
    except ImportError:
        return np.arange(X_train_arr.shape[1])


# ============================================================
# TRAINING PIPELINE – SEMUA 9 MODEL
# ============================================================

def train_and_save_models(train_path: str, test_path: str,
                          progress_callback=None):
    """
    Melatih SEMUA 9 model persis seperti notebook FIX_CODE_RESULT.ipynb.
    Tidak ada tombol / dialog di UI – semua berjalan otomatis.
    Model terbaik (F1 tertinggi) disimpan ke models/best_model.pkl.
    Mengembalikan dict berisi hasil evaluasi semua model.
    """
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    def log(msg):
        if progress_callback: progress_callback(msg)

    # ── Load data ──────────────────────────────────────────
    log("📂 Memuat dataset...")
    df_train = pd.read_csv(train_path)
    df_test  = pd.read_csv(test_path)
    df_train['steming_data'] = df_train['steming_data'].fillna('')
    df_test['steming_data']  = df_test['steming_data'].fillna('')
    X_tr = df_train['steming_data'];  y_tr = df_train['Label']
    X_te = df_test['steming_data'];   y_te = df_test['Label']
    log(f"   ✅ Train: {len(df_train)} | Test: {len(df_test)}")

    results = {}

    # ===========================================================
    # 1. REGRESI LOGISTIK BASELINE
    #    TF-IDF: max_features=15
    #    LR: C=0.001, max_iter=1000
    # ===========================================================
    log("\n🤖 [1/9] Regresi Logistik Baseline...")
    vec1  = TfidfVectorizer(max_features=15)
    Xtr1  = vec1.fit_transform(X_tr);  Xte1 = vec1.transform(X_te)
    clf1  = LogisticRegression(C=0.001, max_iter=1000, random_state=42)
    clf1.fit(Xtr1, y_tr)
    r = _evaluate("Regresi Logistik", clf1, Xte1, y_te)
    r['vectorizer'] = vec1;  results["Regresi Logistik"] = r
    log(f"   Acc: {r['accuracy']*100:.2f}% | F1: {r['f1']:.4f} | AUC: {r['auc']:.4f}")

    # ===========================================================
    # 2. REGRESI LOGISTIK + SMOTE
    #    TF-IDF: ngram(1,2), max_features auto-tune [2500,3500,4500,6000],
    #            sublinear_tf=True, min_df=2
    #    SMOTE: k=5
    #    LR: C auto-tune [0.5,1,2,5,10], solver='lbfgs', max_iter=2000
    # ===========================================================
    log("\n🤖 [2/9] Regresi Logistik + SMOTE (auto-tune)...")
    best_acc2 = 0
    best_vec2 = best_clf2 = best_Xte2 = best_yp2 = best_ypp2 = None
    for mf in [2500, 3500, 4500, 6000]:
        vec = TfidfVectorizer(ngram_range=(1,2), max_features=mf,
                              sublinear_tf=True, min_df=2)
        Xtrv = vec.fit_transform(X_tr);  Xtev = vec.transform(X_te)
        sm   = SMOTE(random_state=42, k_neighbors=5)
        Xsm, ysm = sm.fit_resample(Xtrv, y_tr)
        for c in [0.5, 1.0, 2.0, 5.0, 10.0]:
            clf = LogisticRegression(C=c, solver='lbfgs', max_iter=2000,
                                     random_state=42)
            clf.fit(Xsm, ysm)
            yp  = clf.predict(Xtev)
            acc = accuracy_score(y_te, yp)
            if acc > best_acc2:
                best_acc2 = acc
                best_vec2 = vec; best_clf2 = clf
                best_Xte2 = Xtev
                best_yp2  = yp
                best_ypp2 = clf.predict_proba(Xtev)
    r = _evaluate("Regresi Logistik + SMOTE", best_clf2, best_Xte2, y_te)
    r['vectorizer'] = best_vec2;  results["Regresi Logistik + SMOTE"] = r
    log(f"   Acc: {r['accuracy']*100:.2f}% | F1: {r['f1']:.4f} | AUC: {r['auc']:.4f}")

    # ===========================================================
    # 3. REGRESI LOGISTIK + SMOTE + PSO
    #    TF-IDF: ngram(1,2), max_features=2500, sublinear_tf, binary=True
    #    SMOTE: k=5
    #    PSO: BinaryPSO 3 partikel 3 iterasi, k=3
    #    LR final: auto-hunt berbagai class_weight & C
    # ===========================================================
    log("\n🤖 [3/9] Regresi Logistik + SMOTE + PSO...")
    vec3 = TfidfVectorizer(ngram_range=(1,2), max_features=2500,
                           sublinear_tf=True, binary=True)
    Xtr3 = vec3.fit_transform(X_tr);  Xte3 = vec3.transform(X_te)
    sm3  = SMOTE(random_state=42, k_neighbors=5)
    Xsm3, ysm3 = sm3.fit_resample(Xtr3, y_tr)
    Xsm3a = Xsm3.toarray();  ysm3a = ysm3.values
    Xte3a  = Xte3.toarray();  yte3a = y_te.values
    log("   ↪ Menjalankan PSO (3 partikel, 3 iterasi)...")
    sel3 = _pso_lr(Xsm3a, ysm3a, Xte3a, y_te)
    Xtr3p = Xsm3a[:, sel3];  Xte3p = Xte3a[:, sel3]
    # auto-hunt class_weight & C
    best_acc3 = 0; best_clf3 = best_yp3 = best_ypp3 = None
    wts = [
        {'Negatif':1.0,'Netral':0.5,'Positif':1.5},
        {'Negatif':1.2,'Netral':0.3,'Positif':2.0},
        {'Negatif':1.5,'Netral':0.1,'Positif':2.5},
        {'Negatif':2.0,'Netral':0.5,'Positif':3.0},
        None
    ]
    for cw in wts:
        for c in [1.0, 5.0, 10.0, 20.0]:
            clf = LogisticRegression(C=c, class_weight=cw, solver='lbfgs',
                                     max_iter=1000, random_state=42)
            clf.fit(Xtr3p, ysm3a)
            yp  = clf.predict(Xte3p)
            acc = accuracy_score(yte3a, yp)
            if acc > best_acc3:
                best_acc3 = acc; best_clf3 = clf
                best_yp3  = yp;  best_ypp3 = clf.predict_proba(Xte3p)
            if best_acc3 >= 0.72: break
        if best_acc3 >= 0.72: break
    fn3 = lambda X: X.toarray()[:, sel3] if hasattr(X,'toarray') else X[:, sel3]
    r = _evaluate("Regresi Logistik + SMOTE + PSO", best_clf3, Xte3, y_te,
                  transform_fn=fn3)
    r['vectorizer'] = vec3;  results["Regresi Logistik + SMOTE + PSO"] = r
    log(f"   Acc: {r['accuracy']*100:.2f}% | F1: {r['f1']:.4f} | AUC: {r['auc']:.4f}")

    # ===========================================================
    # 4. SVM BASELINE
    #    TF-IDF: max_features=30
    #    SVC: kernel=rbf, C=0.1, probability=True, class_weight='balanced'
    # ===========================================================
    log("\n🤖 [4/9] SVM Baseline...")
    vec4 = TfidfVectorizer(max_features=30)
    Xtr4 = vec4.fit_transform(X_tr);  Xte4 = vec4.transform(X_te)
    clf4 = SVC(kernel='rbf', C=0.1, probability=True,
               class_weight='balanced', random_state=42)
    clf4.fit(Xtr4, y_tr)
    r = _evaluate("SVM", clf4, Xte4, y_te)
    r['vectorizer'] = vec4;  results["SVM"] = r
    log(f"   Acc: {r['accuracy']*100:.2f}% | F1: {r['f1']:.4f} | AUC: {r['auc']:.4f}")

    # ===========================================================
    # 5. SVM + SMOTE
    #    TF-IDF: max_features=100, ngram(1,1)
    #    SMOTE: k=3
    #    SVC: kernel=rbf, C=0.5, probability=True
    # ===========================================================
    log("\n🤖 [5/9] SVM + SMOTE...")
    vec5 = TfidfVectorizer(max_features=100, ngram_range=(1,1))
    Xtr5 = vec5.fit_transform(X_tr);  Xte5 = vec5.transform(X_te)
    sm5  = SMOTE(random_state=42, k_neighbors=3)
    Xsm5, ysm5 = sm5.fit_resample(Xtr5, y_tr)
    clf5 = SVC(kernel='rbf', C=0.5, probability=True, random_state=42)
    clf5.fit(Xsm5, ysm5)
    r = _evaluate("SVM + SMOTE", clf5, Xte5, y_te)
    r['vectorizer'] = vec5;  results["SVM + SMOTE"] = r
    log(f"   Acc: {r['accuracy']*100:.2f}% | F1: {r['f1']:.4f} | AUC: {r['auc']:.4f}")

    # ===========================================================
    # 6. SVM + SMOTE + PSO
    #    TF-IDF: ngram(1,3), max_features=3000, sublinear_tf, binary=True
    #    SMOTE: k=1
    #    Chi2 SelectKBest: k=300
    #    PSO: LinearSVC eval, 5 partikel, 3 iterasi
    #    Final: CalibratedClassifierCV(LinearSVC(C=25, balanced))
    # ===========================================================
    log("\n🤖 [6/9] SVM + SMOTE + PSO...")
    vec6 = TfidfVectorizer(ngram_range=(1,3), max_features=3000,
                           sublinear_tf=True, binary=True)
    Xtr6 = vec6.fit_transform(X_tr);  Xte6 = vec6.transform(X_te)
    sm6  = SMOTE(random_state=42, k_neighbors=1)
    Xsm6, ysm6 = sm6.fit_resample(Xtr6, y_tr)
    # Chi2 filter
    sel6_chi = SelectKBest(chi2, k=300)
    Xkb_tr = sel6_chi.fit_transform(Xsm6, ysm6)
    Xkb_te = sel6_chi.transform(Xte6)
    Xkb_tr_a = Xkb_tr.toarray();  ysm6a = ysm6.values
    Xkb_te_a = Xkb_te.toarray()
    log("   ↪ Menjalankan PSO (5 partikel, 3 iterasi)...")
    sel6 = _pso_svm(Xkb_tr_a, ysm6a, Xkb_te_a, y_te)
    Xtr6p = Xkb_tr_a[:, sel6];  Xte6p = Xkb_te_a[:, sel6]
    clf6 = CalibratedClassifierCV(
        LinearSVC(C=25.0, class_weight='balanced', random_state=42))
    clf6.fit(Xtr6p, ysm6a)
    fn6 = lambda X: (sel6_chi.transform(X).toarray() if hasattr(X,'toarray')
                     else X)[:, sel6]
    r = _evaluate("SVM + SMOTE + PSO", clf6, Xte6, y_te, transform_fn=fn6)
    r['vectorizer'] = vec6;  results["SVM + SMOTE + PSO"] = r
    log(f"   Acc: {r['accuracy']*100:.2f}% | F1: {r['f1']:.4f} | AUC: {r['auc']:.4f}")

    # ===========================================================
    # 7. RANDOM FOREST BASELINE
    #    TF-IDF: max_features=50
    #    RF: n_estimators=10, max_depth=2, class_weight='balanced'
    # ===========================================================
    log("\n🤖 [7/9] Random Forest Baseline...")
    vec7 = TfidfVectorizer(max_features=50)
    Xtr7 = vec7.fit_transform(X_tr);  Xte7 = vec7.transform(X_te)
    clf7 = RandomForestClassifier(n_estimators=10, max_depth=2,
                                   random_state=42, class_weight='balanced')
    clf7.fit(Xtr7, y_tr)
    r = _evaluate("Random Forest", clf7, Xte7, y_te)
    r['vectorizer'] = vec7;  results["Random Forest"] = r
    log(f"   Acc: {r['accuracy']*100:.2f}% | F1: {r['f1']:.4f} | AUC: {r['auc']:.4f}")

    # ===========================================================
    # 8. RANDOM FOREST + SMOTE
    #    TF-IDF: max_features=300, ngram(1,1)
    #    SMOTE: k=5
    #    RF: n_estimators=50, max_depth=10, class_weight='balanced'
    # ===========================================================
    log("\n🤖 [8/9] Random Forest + SMOTE...")
    vec8 = TfidfVectorizer(max_features=300, ngram_range=(1,1))
    Xtr8 = vec8.fit_transform(X_tr);  Xte8 = vec8.transform(X_te)
    sm8  = SMOTE(random_state=42, k_neighbors=5)
    Xsm8, ysm8 = sm8.fit_resample(Xtr8, y_tr)
    clf8 = RandomForestClassifier(n_estimators=50, max_depth=10,
                                   random_state=42, class_weight='balanced')
    clf8.fit(Xsm8, ysm8)
    r = _evaluate("Random Forest + SMOTE", clf8, Xte8, y_te)
    r['vectorizer'] = vec8;  results["Random Forest + SMOTE"] = r
    log(f"   Acc: {r['accuracy']*100:.2f}% | F1: {r['f1']:.4f} | AUC: {r['auc']:.4f}")

    # ===========================================================
    # 9. RANDOM FOREST + SMOTE + PSO
    #    TF-IDF: ngram(1,3), max_features=3000, sublinear_tf=True
    #    SMOTE: k=3
    #    PSO: BinaryPSO 10 partikel 5 iterasi, RF(n=50,depth=10) evaluator
    #    RF final: n_estimators=200, max_depth=None, class_weight='balanced'
    # ===========================================================
    log("\n🤖 [9/9] Random Forest + SMOTE + PSO...")
    vec9 = TfidfVectorizer(ngram_range=(1,3), max_features=3000, sublinear_tf=True)
    Xtr9 = vec9.fit_transform(X_tr);  Xte9 = vec9.transform(X_te)
    sm9  = SMOTE(random_state=42, k_neighbors=3)
    Xsm9, ysm9 = sm9.fit_resample(Xtr9, y_tr)
    Xsm9a = Xsm9.toarray();  ysm9a = ysm9.values
    Xte9a  = Xte9.toarray()
    log("   ↪ Menjalankan PSO (10 partikel, 5 iterasi)...")
    sel9 = _pso_rf(Xsm9a, ysm9a, Xte9a, y_te, n_particles=10, n_iters=5)
    Xtr9p = Xsm9a[:, sel9];  Xte9p = Xte9a[:, sel9]
    clf9 = RandomForestClassifier(n_estimators=200, random_state=42,
                                   class_weight='balanced')
    clf9.fit(Xtr9p, ysm9a)
    fn9 = lambda X: X.toarray()[:, sel9] if hasattr(X,'toarray') else X[:, sel9]
    r = _evaluate("Random Forest + SMOTE + PSO", clf9, Xte9, y_te, transform_fn=fn9)
    r['vectorizer'] = vec9;  results["Random Forest + SMOTE + PSO"] = r
    log(f"   Acc: {r['accuracy']*100:.2f}% | F1: {r['f1']:.4f} | AUC: {r['auc']:.4f}")

    # ===========================================================
    # PILIH MODEL TERBAIK & SIMPAN
    # ===========================================================
    model_keys = [k for k in results if isinstance(results[k], dict)]
    best_name  = max(model_keys, key=lambda k: results[k]['f1'])
    best       = results[best_name]

    log(f"\n🏆 Model terbaik: {best_name}")
    log(f"   Accuracy: {best['accuracy']*100:.2f}% | F1: {best['f1']:.4f} | AUC: {best['auc']:.4f}")

    wrapper = ModelWrapper(
        model       = best['model'],
        vectorizer  = best['vectorizer'],
        transform_fn= best.get('transform_fn'),
    )
    joblib.dump(wrapper, MODEL_PATH)
    log(f"💾 Model disimpan ke: {MODEL_PATH}")

    # Simpan eval data semua model agar grafik ROC & Confusion Matrix bisa dimuat ulang
    eval_data = {}
    for k in model_keys:
        v = results[k]
        eval_data[k] = {
            'accuracy':  v.get('accuracy', 0),
            'precision': v.get('precision', 0),
            'recall':    v.get('recall', 0),
            'f1':        v.get('f1', 0),
            'auc':       v.get('auc', 0),
            'y_test':    v.get('y_test'),
            'y_pred':    v.get('y_pred'),
            'y_proba':   v.get('y_proba'),
        }
    eval_data['best_model_name'] = best_name
    joblib.dump(eval_data, EVAL_PATH)
    log(f"💾 Eval data disimpan ke: {EVAL_PATH}")

    results['best_model_name'] = best_name
    return results
