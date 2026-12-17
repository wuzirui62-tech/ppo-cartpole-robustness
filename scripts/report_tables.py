from pathlib import Path

import matplotlib as mpl
import pandas as pd
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


CONTRASTS = {
    "iid01": "IID 0.01 − clean",
    "iid02": "IID 0.02 − clean",
    "iid04": "IID 0.04 − clean",
    "bias02": "Bias 0.02 − clean",
    "bias02_vs_iid02": "Bias 0.02 − IID 0.02",
}
TESTS = {"iid": "IID noise", "bias": "Persistent bias"}


def _fonts(folder):
    styles = ("Regular", "Bold")
    local = [folder / f"Caladea-{style}.ttf" for style in styles]
    if all(file.is_file() for file in local):
        return [font_manager.FontProperties(fname=str(file), size=10) for file in local]
    family = "Caladea" if any(f.name == "Caladea" for f in font_manager.fontManager.ttflist) else "STIXGeneral"
    return [font_manager.FontProperties(family=family, weight=style.lower(),
                                        size=10 if family == "Caladea" else 10.6)
            for style in styles]


def _rows(data, by_test):
    header = ["Training contrast (rad)", "Mean ± SD", "95% CI", "Gains"]
    yield ["Test error", *header] if by_test else header
    for mode in TESTS if by_test else [None]:
        subset = data.loc[data.test_error == mode] if by_test else data
        indexed = subset.set_index("comparison", verify_integrity=True)
        for key, label in CONTRASTS.items():
            row = indexed.loc[key]
            mean = f"{row.mean_delta:+.1f} ± {row.sample_sd:.1f}".replace("-", "−")
            ci = f"[{row.ci_lower:.1f}, {row.ci_upper:.1f}]".replace("-", "−")
            gains = f"{int(row.positive_seeds)}/{int(row.n)}"
            prefix = [TESTS[mode]] if by_test else []
            yield [*prefix, label, mean, ci, gains]


def _table(rows, by_test, fonts):
    widths = [93.55, 119.05, 90.7, 119.05, 59.55] if by_test else [155.9, 113.4, 133.25, 79.35]
    width, height = 3036, 1227 if by_test else 680
    fig = Figure(figsize=(width / 450, height / 450), dpi=450, facecolor="white")
    FigureCanvasAgg(fig)
    w, h = width * 72 / 450, height * 72 / 450
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.axis("off")
    left = (w - sum(widths)) / 2
    top = (h - len(rows) * 17.4 - (0.85 if by_test else 0)) / 2
    for i, row in enumerate(rows):
        if by_test and i == 6:
            ax.add_patch(Rectangle((left, top), sum(widths), 0.85, fc="#6D879A", ec="none"))
            top += 0.85
        background = "#19344C" if not i else ("#ECF2F5" if i % 2 else "#F8FAFB")
        ax.add_patch(Rectangle((left, top), sum(widths), 17.4, fc=background, ec="none"))
        x = left
        for j, (text, column_width) in enumerate(zip(row, widths)):
            indent = j < len(row) - 3
            ax.text(x + (5.5 if indent else column_width / 2), top + 12.85, text,
                    va="baseline", ha="left" if indent else "center",
                    fontproperties=fonts[int(i == 0)], color="#172D3B" if i else "white")
            x += column_width
        top += 17.4
    return fig


def render(derived, figures):
    derived, figures = Path(derived), Path(figures)
    figures.mkdir(parents=True, exist_ok=True)
    fonts = _fonts(figures.parent / "fonts")
    tables = {"table_1_paired_auc": True, "table_2_error_contrasts": False}
    with mpl.rc_context({"pdf.fonttype": 42, "text.usetex": False, "savefig.bbox": None}):
        for name, by_test in tables.items():
            data = pd.read_csv(derived / f"{name}.csv")
            fig = _table(list(_rows(data, by_test)), by_test, fonts)
            fig.savefig(figures / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
            fig.savefig(figures / f"{name}.png", dpi=450)
            fig.clear()
