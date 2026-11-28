"""Assemble the v2 baseline comparison table (10 classes, 200-gang test).

Reads baselines/results/{basic,advanced}/{variant}/*.json and emits the tex
mirroring moderate_comparison_table.tex but with two feature settings
(Original, + One-hot Signal); the +LLM Embedding setting was dropped because
the embedding API is rate-limited to ~70s/text (2026-08-13), making full-scale
generation infeasible. Our Pipeline row is filled from the v10 delivery values
(accuracy / macro-F1) passed as constants.

Run on remote (from experiment_evidence_v2/):
  python3 baselines/bb_make_table.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_ROOT = os.path.join(HERE, 'results')
OUT_TEX = os.path.join(HERE, '..', 'comparison', 'v2_comparison_table.tex')

OUR_ACC = 80.50
OUR_F1 = 80.59

VARIANTS = ['original', 'one_hot_signal']

# method -> list of result files (relative to variant dir) in row order
BASIC_FILES = {
    'rf_graph_x': ['rf_graph_x.json'],
    'xgboost': ['xgboost_graph_x.json'],
    'pgdetector': ['rf_pgdetector.json'],
    'ego_graph': ['rf_ego_graph.json'],
}
GNN_FILES = {
    'gcn': ['gcn.json'],
    'gin': ['gin.json'],
    'graphsage': ['graphsage.json'],
}
ADV_FILES = {
    'g2gnn': ['g2gnn.json'],
    'rahnet': ['rahnet.json'],
    'n2g': ['n2g.json'],
}


def load_results():
    """Return {(variant, method): (acc, f1) or None}."""
    out = {}
    for variant in VARIANTS:
        for model, files in {**BASIC_FILES, **GNN_FILES, **ADV_FILES}.items():
            acc = f1 = None
            group = 'basic' if (model in BASIC_FILES or model in GNN_FILES) else 'advanced'
            for fn in files:
                path = os.path.join(RESULT_ROOT, group, variant, fn)
                if not os.path.exists(path):
                    continue
                data = json.load(open(path))
                r = data.get('results')
                if r:
                    acc = r.get('accuracy')
                    f1 = r.get('macro_f1')
                    break
            out[(variant, model)] = (acc, f1) if acc is not None else None
    return out


def fmt(v):
    if v is None:
        return '--'
    return f'{v * 100:.2f}'


def main():
    res = load_results()

    def row(method):
        cells = []
        for variant in VARIANTS:
            r = res.get((variant, method))
            if r is None:
                cells.append(('--', '--'))
            else:
                cells.append((fmt(r[0]), fmt(r[1])))
        return cells

    # underline = best baseline macro-F1 per variant
    baseline_f1 = {}
    for variant in VARIANTS:
        best = max(((res[(variant, m)][1], m) for m in
                    list(BASIC_FILES) + list(GNN_FILES) + list(ADV_FILES)
                    if res.get((variant, m))), default=(None, None))
        baseline_f1[variant] = best[1] if best[1] is not None else None

    def cell(method, variant, acc, f1):
        a, f = acc, f1
        f_out = f'\\underline{{{f}}}' if baseline_f1[variant] == method else f
        return f'{a} & {f_out}'

    lines = []
    lines.append('\\begin{table*}[t]')
    lines.append('\\centering')
    lines.append('\\caption{')
    lines.append('Comparison of classification performance on the v2 test set (200 gangs, 10 classes).')
    lines.append('All baseline models are evaluated under two feature settings: original features')
    lines.append('and one-hot signal features derived from the new dual-source evidence.')
    lines.append('``--'' denotes results that are still running or unavailable.')
    lines.append('}')
    lines.append('\\label{tab:v2_comparison}')
    lines.append('\\resizebox{\\textwidth}{!}{')
    lines.append('\\begin{tabular}{llcccc}')
    lines.append('\\toprule')
    lines.append('\\multirow{2}{*}{Category}')
    lines.append('& \\multirow{2}{*}{Method}')
    lines.append('& \\multicolumn{2}{c}{Original}')
    lines.append('& \\multicolumn{2}{c}{+ One-hot Signal} \\\\')
    lines.append('\\cmidrule(lr){3-4}')
    lines.append('\\cmidrule(lr){5-6}')
    lines.append('& & Acc. & Macro-F1 & Acc. & Macro-F1 \\\\')
    lines.append('\\midrule')
    lines.append('')
    lines.append('\\multirow{2}{*}{Ours}')
    lines.append('& \\textbf{Our Pipeline}')
    lines.append(f'& \\multicolumn{{4}}{{c}}{{')
    lines.append(f'\\textbf{{Acc. {OUR_ACC:.2f}}} \\quad / \\quad \\textbf{{Macro-F1 {OUR_F1:.2f}}}')
    lines.append('} \\\\')
    lines.append('\\midrule')
    lines.append('')
    lines.append('\\multirow{2}{*}{Traditional ML}')
    for m, label in [('rf_graph_x', 'Random Forest'), ('xgboost', 'XGBoost')]:
        cells = row(m)
        parts = [cell(m, VARIANTS[i], c[0], c[1]) for i, c in enumerate(cells)]
        lines.append(f'& {label}')
        lines.append(f'& {" & ".join(parts)} \\\\')
    lines.append('\\midrule')
    lines.append('')
    lines.append('\\multirow{2}{*}{Feature-based}')
    for m, label in [('pgdetector', 'PGDetector'), ('ego_graph', 'Ego-Graph')]:
        cells = row(m)
        parts = [cell(m, VARIANTS[i], c[0], c[1]) for i, c in enumerate(cells)]
        lines.append(f'& {label}')
        lines.append(f'& {" & ".join(parts)} \\\\')
    lines.append('\\midrule')
    lines.append('')
    lines.append('\\multirow{3}{*}{Standard GNN}')
    for m, label in [('gcn', 'GCN'), ('gin', 'GIN'), ('graphsage', 'GraphSAGE')]:
        cells = row(m)
        parts = [cell(m, VARIANTS[i], c[0], c[1]) for i, c in enumerate(cells)]
        lines.append(f'& {label}')
        lines.append(f'& {" & ".join(parts)} \\\\')
    lines.append('\\midrule')
    lines.append('')
    lines.append('\\multirow{3}{*}{Advanced GNN}')
    for m, label in [('g2gnn', 'G2GNN'), ('rahnet', 'RAHNet'), ('n2g', 'N2G')]:
        cells = row(m)
        parts = [cell(m, VARIANTS[i], c[0], c[1]) for i, c in enumerate(cells)]
        lines.append(f'& {label}')
        lines.append(f'& {" & ".join(parts)} \\\\')
    lines.append('\\bottomrule')
    lines.append('\\end{tabular}')
    lines.append('}')
    lines.append('\\vspace{0.5em}')
    lines.append('\\begin{flushleft}')
    lines.append('\\footnotesize')
    lines.append('\\textit{Note.} Acc. and Macro-F1 are reported in percentage.')
    lines.append('The best baseline Macro-F1 under each feature setting is underlined.')
    lines.append('Our Pipeline uses dual-source (trace summary + graph structure summary) textual')
    lines.append('evidence, while baseline models use structured graph features and optional')
    lines.append('one-hot signal features derived from the same evidence.')
    lines.append('\\end{flushleft}')
    lines.append('\\end{table*}')

    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    with open(OUT_TEX, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('Wrote:', OUT_TEX)

    # also print a compact markdown summary
    print('\n=== summary ===')
    print(f"{'method':12s} {'orig acc/f1':>18s} {'+sig acc/f1':>18s} {'+llm acc/f1':>18s}")
    for m in (list(BASIC_FILES) + list(GNN_FILES) + list(ADV_FILES)):
        cells = row(m)
        print(f"{m:12s} " + ' '.join(f'{a:>8s}/{f:<8s}' for a, f in cells))
    for variant in VARIANTS:
        print(f'best baseline macro-F1 [{variant}]:', baseline_f1[variant])


if __name__ == '__main__':
    main()
