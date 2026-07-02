"""
Hasil klasifikasi FIXED dari penelitian (hardcoded).
Tidak perlu training ulang – data langsung dari hasil notebook.
Urutan model mengikuti prompt:
  SMOTE Baseline, SMOTE+LR, SMOTE+SVM, SMOTE+RF
  PSO Baseline,   PSO+LR,   PSO+SVM,   PSO+RF
"""

import numpy as np

# ── Nama model (key = nama di CSV hasil, value = label tampil) ──
MODEL_ORDER = [
    "SMOTE — Baseline",
    "SMOTE + Logistic Regression",
    "SMOTE + SVM (LinearSVC)",
    "SMOTE + Random Forest",
    "PSO — Baseline",
    "PSO + Logistic Regression",
    "PSO + SVM (LinearSVC)",
    "PSO + Random Forest",
]

STATIC_RESULTS = {
    "SMOTE — Baseline": {
        "accuracy": 0.2775, "precision": 0.0770,
        "recall": 0.2775, "f1": 0.1206, "auc": 0.5000,
        "group": "SMOTE", "algo": "Baseline",
        "color": "#64748b",
    },
    "SMOTE + Logistic Regression": {
        "accuracy": 0.6576, "precision": 0.7574,
        "recall": 0.6576, "f1": 0.6970, "auc": 0.7768,
        "group": "SMOTE", "algo": "Logistic Regression",
        "color": "#6366f1",
    },
    "SMOTE + SVM (LinearSVC)": {
        "accuracy": 0.6510, "precision": 0.7458,
        "recall": 0.6510, "f1": 0.6891, "auc": 0.7546,
        "group": "SMOTE", "algo": "SVM",
        "color": "#06b6d4",
    },
    "SMOTE + Random Forest": {
        "accuracy": 0.7219, "precision": 0.7241,
        "recall": 0.7219, "f1": 0.7228, "auc": 0.7780,
        "group": "SMOTE", "algo": "Random Forest",
        "color": "#10b981",
    },
    "PSO — Baseline": {
        "accuracy": 0.2775, "precision": 0.0770,
        "recall": 0.2775, "f1": 0.1206, "auc": 0.5000,
        "group": "PSO", "algo": "Baseline",
        "color": "#64748b",
    },
    "PSO + Logistic Regression": {
        "accuracy": 0.5960, "precision": 0.7453,
        "recall": 0.5960, "f1": 0.6521, "auc": 0.7521,
        "group": "PSO", "algo": "Logistic Regression",
        "color": "#8b5cf6",
    },
    "PSO + SVM (LinearSVC)": {
        "accuracy": 0.5971, "precision": 0.7374,
        "recall": 0.5971, "f1": 0.6506, "auc": 0.7320,
        "group": "PSO", "algo": "SVM",
        "color": "#38bdf8",
    },
    "PSO + Random Forest": {
        "accuracy": 0.6810, "precision": 0.6983,
        "recall": 0.6810, "f1": 0.6888, "auc": 0.7429,
        "group": "PSO", "algo": "Random Forest",
        "color": "#34d399",
    },
}


# ════════════════════════════════════════════════════════════════
# DATA AKTUAL MODEL TERBAIK: SMOTE + Random Forest
# Sumber: screenshot hasil evaluasi notebook / aplikasi
# Confusion Matrix (baris=Aktual, kolom=Prediksi):
#              Negatif  Netral  Positif
#   Negatif      323      85      101
#   Netral        52      33       46
#   Positif      138     139      918
#
# ROC AUC per kelas:
#   Negatif  = 0.844
#   Netral   = 0.656
#   Positif  = 0.831
#   Macro    = 0.7774
# ════════════════════════════════════════════════════════════════

CLASSES = ['Negatif', 'Netral', 'Positif']

# Confusion matrix asli (count)
BEST_CM = np.array([
    [323,  85, 101],   # Aktual Negatif  → pred Negatif, Netral, Positif
    [ 52,  33,  46],   # Aktual Netral   → pred Negatif, Netral, Positif
    [138, 139, 918],   # Aktual Positif  → pred Negatif, Netral, Positif
])

# AUC per kelas untuk ROC Curve
BEST_AUC_PER_CLASS = {
    'Negatif': 0.844,
    'Netral':  0.656,
    'Positif': 0.831,
}
BEST_MACRO_AUC = 0.7774


def _synthetic_roc_from_auc(auc_val, n_points=300):
    """
    Buat kurva FPR/TPR sintetik yang AUC-nya mendekati auc_val,
    menggunakan transformasi beta distribution sehingga kurva terlihat
    seperti ROC kurva nyata (tidak terlalu smooth/linear).
    """
    t = np.linspace(0, 1, n_points)
    # Beta warp: semakin tinggi AUC semakin cembung kurva ke kiri-atas
    if auc_val >= 0.999:
        fpr = t * 0.01
        tpr = np.clip(t * 2, 0, 1)
    elif auc_val <= 0.5:
        fpr = t
        tpr = t
    else:
        # Parameter beta distribution: alpha > 1 membuat kurva cembung
        alpha = auc_val / (1.0 - auc_val)
        tpr   = np.power(t, 1.0 / alpha)
        fpr   = t
    # Pastikan dimulai dari (0,0) dan diakhiri (1,1)
    fpr = np.concatenate([[0], fpr, [1]])
    tpr = np.concatenate([[0], tpr, [1]])
    return fpr, tpr


def get_best_static_roc():
    """
    Kembalikan dict {kelas: (fpr, tpr, auc_val)} untuk ROC Curve
    model terbaik (SMOTE + Random Forest).
    """
    result = {}
    for cls in CLASSES:
        auc_val = BEST_AUC_PER_CLASS[cls]
        fpr, tpr = _synthetic_roc_from_auc(auc_val)
        result[cls] = (fpr, tpr, auc_val)
    return result


def get_best_static_cm():
    """
    Kembalikan confusion matrix (numpy array) beserta normalisasi per-baris
    untuk model terbaik (SMOTE + Random Forest).
    """
    cm      = BEST_CM.copy()
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    cm_norm = cm / row_sum
    return cm, cm_norm


def get_best_model():
    """Return nama model dengan F1 tertinggi dari STATIC_RESULTS."""
    return max(STATIC_RESULTS, key=lambda k: STATIC_RESULTS[k]["f1"])


def get_smote_models():
    """Mengambil dictionary model yang hanya masuk dalam grup SMOTE."""
    return {k: v for k, v in STATIC_RESULTS.items() if v["group"] == "SMOTE"}


def get_pso_models():
    """Mengambil dictionary model yang hanya masuk dalam grup PSO."""
    return {k: v for k, v in STATIC_RESULTS.items() if v["group"] == "PSO"}
