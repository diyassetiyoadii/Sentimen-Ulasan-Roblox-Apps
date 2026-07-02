import numpy as np
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize

CLASSES = ['Negatif', 'Netral', 'Positif']
COLORS = {
    'Negatif': '#ef4444',
    'Netral': '#f59e0b',
    'Positif': '#22c55e',
}
DARK_BG = '#0f172a'
CARD_BG = '#1e293b'
TEXT_COLOR = '#e2e8f0'


def get_evaluation_metrics(results: dict, model_name: str = None) -> dict:
    """
    Ambil metrik evaluasi dari dict results training.
    Jika model_name None, ambil best model.
    """
    if model_name is None:
        model_name = results.get('best_model_name')

    data = results.get(model_name, {})
    return {
        'model_name': model_name,
        'accuracy': data.get('accuracy', 0),
        'precision': data.get('precision', 0),
        'recall': data.get('recall', 0),
        'f1': data.get('f1', 0),
        'auc': data.get('auc', 0),
        'y_test': data.get('y_test'),
        'y_pred': data.get('y_pred'),
        'y_proba': data.get('y_proba'),
    }


def plot_confusion_matrix(y_test, y_pred) -> go.Figure:
    """Buat Confusion Matrix interaktif menggunakan Plotly."""
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)

    # Normalisasi untuk warna
    cm_norm = cm.astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm = cm / row_sums

    text_values = []
    for i in range(len(CLASSES)):
        row = []
        for j in range(len(CLASSES)):
            row.append(f"<b>{cm[i][j]}</b><br>({cm_norm[i][j]*100:.1f}%)")
        text_values.append(row)

    fig = go.Figure(data=go.Heatmap(
        z=cm_norm,
        x=CLASSES,
        y=CLASSES,
        text=text_values,
        texttemplate="%{text}",
        textfont={"size": 14, "color": "white"},
        colorscale=[
            [0.0, '#1e3a5f'],
            [0.4, '#1d4ed8'],
            [0.7, '#3b82f6'],
            [1.0, '#7dd3fc'],
        ],
        showscale=True,
        colorbar=dict(
            tickfont=dict(color=TEXT_COLOR),
            title=dict(text="Proporsi", font=dict(color=TEXT_COLOR))
        )
    ))

    fig.update_layout(
        title=dict(
            text="Confusion Matrix",
            font=dict(size=18, color=TEXT_COLOR),
            x=0.5
        ),
        xaxis=dict(
            title=dict(text="Prediksi", font=dict(color=TEXT_COLOR)),
            tickfont=dict(color=TEXT_COLOR, size=13),
        ),
        yaxis=dict(
            title=dict(text="Aktual", font=dict(color=TEXT_COLOR)),
            tickfont=dict(color=TEXT_COLOR, size=13),
            autorange='reversed'
        ),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=60, r=20, t=60, b=60),
        height=420,
    )
    return fig


def plot_roc_curve(y_test, y_proba) -> go.Figure:
    """Buat ROC Curve interaktif menggunakan Plotly."""
    y_test_bin = label_binarize(y_test, classes=CLASSES)
    n_classes = y_test_bin.shape[1]

    color_list = ['#ef4444', '#f59e0b', '#22c55e']

    fig = go.Figure()

    auc_scores = []
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        auc_scores.append(roc_auc)

        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'{CLASSES[i]} (AUC = {roc_auc:.3f})',
            line=dict(color=color_list[i], width=2.5),
        ))

    # Garis acak
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Garis Acak',
        line=dict(color='#64748b', width=1.5, dash='dash'),
    ))

    macro_auc = np.mean(auc_scores)

    fig.update_layout(
        title=dict(
            text=f"ROC Curve — Macro AUC: {macro_auc:.4f}",
            font=dict(size=18, color=TEXT_COLOR),
            x=0.5
        ),
        xaxis=dict(
            title=dict(text="False Positive Rate (FPR)", font=dict(color=TEXT_COLOR)),
            range=[0, 1],
            tickfont=dict(color=TEXT_COLOR),
            gridcolor='#334155',
        ),
        yaxis=dict(
            title=dict(text="True Positive Rate (TPR)", font=dict(color=TEXT_COLOR)),
            range=[0, 1.05],
            tickfont=dict(color=TEXT_COLOR),
            gridcolor='#334155',
        ),
        legend=dict(
            font=dict(color=TEXT_COLOR),
            bgcolor='rgba(0,0,0,0.3)',
            bordercolor='#334155',
        ),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=60, r=20, t=60, b=60),
        height=420,
    )
    return fig


def plot_probability_bar(proba_dict: dict) -> go.Figure:
    """Bar chart probabilitas prediksi."""
    labels = CLASSES
    values = [proba_dict.get(c, 0) * 100 for c in labels]
    bar_colors = [COLORS[c] for c in labels]

    fig = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=bar_colors,
        text=[f"{v:.1f}%" for v in values],
        textposition='outside',
        textfont=dict(color=TEXT_COLOR, size=14),
    ))

    fig.update_layout(
        title=dict(
            text="Probabilitas Kelas (%)",
            font=dict(size=16, color=TEXT_COLOR),
            x=0.5
        ),
        yaxis=dict(
            title=dict(font=dict(color=TEXT_COLOR)),
            range=[0, 115],
            ticksuffix='%',
            tickfont=dict(color=TEXT_COLOR),
            gridcolor='#334155',
        ),
        xaxis=dict(
            tickfont=dict(color=TEXT_COLOR, size=14),
        ),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=40, r=40, t=60, b=40),
        height=320,
        showlegend=False,
    )
    return fig
