from flask import Flask, render_template, request
import json
import plotly
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from math import ceil
import wine_ml as wml

app = Flask(__name__)
app.jinja_env.globals['enumerate'] = enumerate
app.jinja_env.filters['enumerate'] = enumerate

# ── Plotly helpers ─────────────────────────────────────────────────────────────
_FONT = dict(family='Inter, sans-serif', color='#f5e6d3', size=12)
_AXIS = dict(gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.1)',
             tickcolor='rgba(255,255,255,0.3)')

def _layout(**kw):
    base = dict(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=_FONT,
        margin=dict(t=50, b=40, l=40, r=20),
    )
    base.update(kw)
    return base

def to_json(fig):
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


# ── Dashboard ─────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    model_names = list(wml.model_results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3']

    fig = go.Figure()
    for i, name in enumerate(model_names):
        r = wml.model_results[name]
        fig.add_trace(go.Bar(
            name=name,
            x=metric_labels,
            y=[r[m] for m in metrics],
            marker_color=colors[i],
            text=[f'{r[m]:.3f}' for m in metrics],
            textposition='outside',
            textfont=dict(size=10),
        ))
    fig.update_layout(
        **_layout(
            title=None,
            barmode='group',
            yaxis=dict(range=[0.7, 1.08], **_AXIS),
            xaxis=dict(**_AXIS),
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
            height=360,
        )
    )

    return render_template('index.html',
                           dataset_info=wml.dataset_info,
                           class_balance=wml.class_balance,
                           model_results=wml.model_results,
                           best_model_name=wml.best_model_name,
                           best_model_acc=wml.best_model_acc,
                           class_names=wml.class_names,
                           fig_metrics=to_json(fig))


# ── EDA ───────────────────────────────────────────────────────────────────────
@app.route('/eda')
def eda():
    # Class balance bar
    fig_bar = go.Figure()
    for i, (lbl, val, pct) in enumerate(zip(
        wml.class_balance['labels'],
        wml.class_balance['values'],
        wml.class_balance['percentages']
    )):
        fig_bar.add_trace(go.Bar(
            name=lbl, x=[lbl], y=[val],
            marker_color=wml.CLASS_COLORS[i],
            text=[f'{val}<br>({pct}%)'],
            textposition='outside',
            showlegend=False,
        ))
    fig_bar.update_layout(**_layout(
        yaxis=dict(title='Amostras', **_AXIS),
        xaxis=dict(title='Cultivar', **_AXIS),
        height=320,
    ))

    # Pie
    fig_pie = go.Figure(go.Pie(
        labels=wml.class_balance['labels'],
        values=wml.class_balance['values'],
        marker_colors=wml.CLASS_COLORS,
        hole=0.45,
        textinfo='label+percent',
        hovertemplate='%{label}: %{value} amostras<extra></extra>',
    ))
    fig_pie.update_layout(**_layout(
        showlegend=True,
        legend=dict(orientation='h', y=-0.1),
        height=320,
    ))

    # Correlation heatmap
    corr = wml.corr_matrix
    fig_corr = go.Figure(go.Heatmap(
        z=corr.values,
        x=list(corr.columns),
        y=list(corr.index),
        colorscale='RdYlGn',
        zmid=0, zmin=-1, zmax=1,
        text=corr.round(2).values,
        texttemplate='%{text}',
        textfont={'size': 7},
        colorbar=dict(title='r', thickness=12),
    ))
    fig_corr.update_layout(**_layout(
        height=560,
        margin=dict(t=20, b=80, l=160, r=20),
        xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=9)),
    ))

    return render_template('eda.html',
                           dataset_info=wml.dataset_info,
                           class_balance=wml.class_balance,
                           outliers=wml.outliers,
                           desc_stats=wml.desc_stats_dict,
                           stats_by_class=wml.stats_by_class,
                           features=wml.features,
                           class_names=wml.class_names,
                           fig_bar=to_json(fig_bar),
                           fig_pie=to_json(fig_pie),
                           fig_corr=to_json(fig_corr))


# ── Visualizações ──────────────────────────────────────────────────────────────
@app.route('/visualizacoes')
def visualizacoes():
    df = wml.df
    features = wml.features
    cols = 3
    rows = ceil(len(features) / cols)

    # Histograms
    fig_hist = make_subplots(rows=rows, cols=cols, subplot_titles=features,
                              vertical_spacing=0.08, horizontal_spacing=0.06)
    for i, feat in enumerate(features):
        r, c = i // cols + 1, i % cols + 1
        for j, cls in enumerate(wml.class_names):
            subset = df[df['classe'] == cls][feat]
            fig_hist.add_trace(
                go.Histogram(x=subset, name=cls, marker_color=wml.CLASS_COLORS[j],
                             opacity=0.65, showlegend=(i == 0), nbinsx=15,
                             legendgroup=cls),
                row=r, col=c
            )
    fig_hist.update_layout(
        **_layout(height=940, barmode='overlay',
                  legend=dict(orientation='h', y=-0.04, x=0.5, xanchor='center',
                              bgcolor='rgba(0,0,0,0)'),
                  margin=dict(t=30, b=60, l=40, r=20))
    )
    fig_hist.update_xaxes(**_AXIS)
    fig_hist.update_yaxes(**_AXIS)

    # Boxplots
    fig_box = make_subplots(rows=rows, cols=cols, subplot_titles=features,
                             vertical_spacing=0.08, horizontal_spacing=0.06)
    for i, feat in enumerate(features):
        r, c = i // cols + 1, i % cols + 1
        for j, cls in enumerate(wml.class_names):
            subset = df[df['classe'] == cls][feat]
            fig_box.add_trace(
                go.Box(y=subset, name=cls, marker_color=wml.CLASS_COLORS[j],
                       showlegend=(i == 0), legendgroup=cls,
                       boxmean=True, line=dict(width=1.5)),
                row=r, col=c
            )
    fig_box.update_layout(
        **_layout(height=940, boxmode='group',
                  legend=dict(orientation='h', y=-0.04, x=0.5, xanchor='center',
                              bgcolor='rgba(0,0,0,0)'),
                  margin=dict(t=30, b=60, l=40, r=20))
    )
    fig_box.update_xaxes(**_AXIS)
    fig_box.update_yaxes(**_AXIS)

    # Scatter plots
    pairs = [('alcohol', 'proline'), ('flavanoids', 'color_intensity')]
    pair_titles = ['Alcohol × Proline', 'Flavanoids × Color Intensity']
    fig_scatter = make_subplots(rows=1, cols=2, subplot_titles=pair_titles,
                                 horizontal_spacing=0.1)
    for col_idx, (xf, yf) in enumerate(pairs, 1):
        for j, cls in enumerate(wml.class_names):
            subset = df[df['classe'] == cls]
            fig_scatter.add_trace(
                go.Scatter(x=subset[xf], y=subset[yf], mode='markers', name=cls,
                           marker=dict(color=wml.CLASS_COLORS[j], size=8, opacity=0.8,
                                       line=dict(width=1, color='rgba(255,255,255,0.4)')),
                           showlegend=(col_idx == 1), legendgroup=cls),
                row=1, col=col_idx
            )
        fig_scatter.update_xaxes(title_text=xf, row=1, col=col_idx, **_AXIS)
        fig_scatter.update_yaxes(title_text=yf, row=1, col=col_idx, **_AXIS)
    fig_scatter.update_layout(**_layout(
        height=420,
        legend=dict(orientation='h', y=-0.15, x=0.5, xanchor='center'),
    ))

    # Scatter matrix (pairplot)
    top_feats = ['alcohol', 'flavanoids', 'color_intensity', 'proline', 'od280/od315_of_diluted_wines']
    top_labels = ['alcohol', 'flavanoids', 'color_intensity', 'proline', 'od280/od315']
    fig_pair = px.scatter_matrix(
        df[top_feats + ['classe']],
        dimensions=top_feats,
        color='classe',
        color_discrete_sequence=wml.CLASS_COLORS,
        labels={f: l for f, l in zip(top_feats, top_labels)},
        height=640,
    )
    fig_pair.update_traces(diagonal_visible=False, showupperhalf=False,
                            marker=dict(size=4, opacity=0.7,
                                        line=dict(width=0)))
    fig_pair.update_layout(**_layout(
        legend=dict(orientation='h', y=-0.08, x=0.5, xanchor='center'),
        margin=dict(t=20, b=60, l=60, r=20),
    ))

    return render_template('visualizacoes.html',
                           fig_hist=to_json(fig_hist),
                           fig_box=to_json(fig_box),
                           fig_scatter=to_json(fig_scatter),
                           fig_pair=to_json(fig_pair))


# ── Modelos ───────────────────────────────────────────────────────────────────
@app.route('/modelos')
def modelos():
    model_names = list(wml.model_results.keys())
    metrics_list = ['accuracy', 'precision', 'recall', 'f1']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3']

    # Metrics bar chart
    fig_metrics = go.Figure()
    for i, name in enumerate(model_names):
        r = wml.model_results[name]
        fig_metrics.add_trace(go.Bar(
            name=name, x=metric_labels,
            y=[r[m] for m in metrics_list],
            marker_color=colors[i],
            text=[f'{r[m]:.3f}' for m in metrics_list],
            textposition='outside',
            textfont=dict(size=10),
        ))
    fig_metrics.update_layout(**_layout(
        barmode='group',
        yaxis=dict(range=[0.70, 1.08], **_AXIS),
        xaxis=dict(**_AXIS),
        legend=dict(orientation='h', y=-0.15, x=0.5, xanchor='center'),
        height=380,
    ))

    # Confusion matrices (2x2)
    cm_titles = [f'{n} | Acc: {wml.model_results[n]["accuracy"]:.4f}' for n in model_names]
    fig_cm = make_subplots(rows=2, cols=2, subplot_titles=cm_titles,
                            vertical_spacing=0.14, horizontal_spacing=0.1)
    for idx, name in enumerate(model_names):
        r_idx, c_idx = idx // 2 + 1, idx % 2 + 1
        cm = wml.model_results[name]['confusion_matrix']
        fig_cm.add_trace(
            go.Heatmap(z=cm, x=wml.class_names, y=wml.class_names,
                       colorscale=[[0, '#1e0e11'], [1, '#9b2335']],
                       showscale=False,
                       text=cm, texttemplate='<b>%{text}</b>',
                       textfont={'size': 18, 'color': '#f5e6d3'}),
            row=r_idx, col=c_idx
        )
        fig_cm.update_xaxes(tickfont=dict(size=9), row=r_idx, col=c_idx, **_AXIS)
        fig_cm.update_yaxes(tickfont=dict(size=9), row=r_idx, col=c_idx, **_AXIS)
    fig_cm.update_layout(**_layout(height=580, margin=dict(t=60, b=40, l=60, r=20)))

    # Feature importance
    feat_names = [x[0] for x in wml.feature_importances]
    feat_vals = [x[1] for x in wml.feature_importances]
    fig_fi = go.Figure(go.Bar(
        x=feat_vals, y=feat_names,
        orientation='h',
        marker=dict(color=feat_vals, colorscale='Viridis', showscale=True,
                    colorbar=dict(title='', thickness=12)),
        text=[f'{v:.3f}' for v in feat_vals],
        textposition='outside',
        textfont=dict(size=10),
    ))
    fig_fi.update_layout(**_layout(
        xaxis=dict(title='Importância Relativa', **_AXIS),
        yaxis=dict(tickfont=dict(size=10), **_AXIS),
        height=480,
        margin=dict(t=20, b=40, l=200, r=80),
    ))

    # CV boxplot
    fig_cv = go.Figure()
    for i, name in enumerate(model_names):
        fig_cv.add_trace(go.Box(
            y=wml.model_results[name]['cv_scores'],
            name=name,
            marker_color=colors[i],
            boxpoints='all',
            jitter=0.4,
            pointpos=-1.6,
            line=dict(width=2),
        ))
    fig_cv.add_hline(y=1.0, line_dash='dash', line_color='rgba(255,255,255,0.15)')
    fig_cv.update_layout(**_layout(
        yaxis=dict(range=[0.70, 1.06], title='Accuracy', **_AXIS),
        xaxis=dict(**_AXIS),
        showlegend=False,
        height=360,
    ))

    return render_template('modelos.html',
                           model_results=wml.model_results,
                           model_names=model_names,
                           class_names=wml.class_names,
                           split_info=wml.split_info,
                           preproc_comparison=wml.preproc_comparison,
                           best_model_name=wml.best_model_name,
                           best_model_acc=wml.best_model_acc,
                           feature_importances=wml.feature_importances,
                           fig_metrics=to_json(fig_metrics),
                           fig_cm=to_json(fig_cm),
                           fig_fi=to_json(fig_fi),
                           fig_cv=to_json(fig_cv))


# ── Preditor ──────────────────────────────────────────────────────────────────
@app.route('/preditor', methods=['GET', 'POST'])
def preditor():
    prediction_results = None
    input_values_dict = None
    error = None

    if request.method == 'POST':
        try:
            input_values = []
            input_values_dict = {}
            for feat in wml.features:
                safe = wml.feature_stats[feat]['safe_name']
                val = float(request.form.get(safe, wml.feature_stats[feat]['mean']))
                input_values.append(val)
                input_values_dict[feat] = val
            prediction_results = wml.predict(input_values)
        except Exception as e:
            error = str(e)

    return render_template('preditor.html',
                           features=wml.features,
                           feature_stats=wml.feature_stats,
                           class_names=wml.class_names,
                           class_colors=wml.CLASS_COLORS,
                           prediction_results=prediction_results,
                           input_values=input_values_dict,
                           error=error)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
