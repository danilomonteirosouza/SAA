from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt


def _macro_risk_coverage(curves: pd.DataFrame, *, grid_points: int = 101) -> pd.DataFrame:
    """Macro-average selective risk on a common coverage grid.

    Curves are first de-duplicated across alpha because a risk-ranking curve is
    an operating characteristic of the scorer, whereas alpha selects one point
    on that curve. Each experimental unit contributes equal weight. For a target
    coverage, the risk of the smallest attainable threshold reaching at least
    that coverage is used; this respects tied-score threshold groups.
    """
    if curves.empty:
        return pd.DataFrame(columns=["analysis_scope", "method", "coverage", "risk", "n_units"])
    required={"method","coverage","risk"}
    if missing:=required-set(curves.columns):
        raise ValueError(f"risk_coverage.csv missing columns: {sorted(missing)}")
    frame=curves.copy()
    if "analysis_scope" not in frame:
        frame["analysis_scope"]="all"
    unit_candidates=["dataset","model","seed","generator","method","analysis_scope"]
    unit_cols=[c for c in unit_candidates if c in frame.columns]
    dedupe_cols=unit_cols+["coverage","risk"]
    frame=frame.drop_duplicates(subset=dedupe_cols)
    grid=np.linspace(0.0,1.0,int(grid_points))
    records=[]
    for (scope,method), group in frame.groupby(["analysis_scope","method"],dropna=False):
        unit_risks=[]
        grouping=[c for c in unit_cols if c not in {"method","analysis_scope"}]
        iterator=group.groupby(grouping,dropna=False) if grouping else [((),group)]
        for _,curve in iterator:
            curve=curve.sort_values("coverage")
            c=curve["coverage"].to_numpy(float); r=curve["risk"].to_numpy(float)
            if c.size==0 or c[0] > 1e-12 or c[-1] < 1.0-1e-12:
                continue
            values=[]
            for target in grid:
                if target <= 0.0:
                    values.append(0.0); continue
                idx=int(np.searchsorted(c,target,side="left"))
                idx=min(idx,c.size-1)
                values.append(float(r[idx]))
            unit_risks.append(values)
        if not unit_risks:
            continue
        mean=np.mean(np.asarray(unit_risks,float),axis=0)
        for coverage,risk in zip(grid,mean):
            records.append({"analysis_scope":scope,"method":method,"coverage":float(coverage),"risk":float(risk),"n_units":len(unit_risks)})
    return pd.DataFrame(records)


def generate_reports(output_root: Path) -> list[Path]:
    root = Path(output_root)
    csv_dir = root / "csv"
    figure_dir = root / "figures"
    table_dir = root / "tables"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    baseline_path = csv_dir / "baseline_results.csv"
    if baseline_path.exists():
        frame = pd.read_csv(baseline_path)
        if not frame.empty:
            group_cols=[c for c in ["analysis_scope","method","alpha"] if c in frame.columns]
            summary = frame.groupby(group_cols, as_index=False)[["narr", "coverage", "useful_coverage", "aurc"]].mean(numeric_only=True)
            csv_out = table_dir / "method_summary.csv"
            summary.to_csv(csv_out, index=False)
            generated.append(csv_out)
            tex_out = table_dir / "method_summary.tex"
            tex_out.write_text(summary.to_latex(index=False, float_format=lambda x: f"{x:.4f}"), encoding="utf-8")
            generated.append(tex_out)

    curve_path = csv_dir / "risk_coverage.csv"
    if curve_path.exists():
        curves = pd.read_csv(curve_path)
        if not curves.empty:
            macro=_macro_risk_coverage(curves)
            macro_path=table_dir/"risk_coverage_macro.csv"
            macro.to_csv(macro_path,index=False); generated.append(macro_path)
            plot=macro[macro["analysis_scope"]=="primary"] if "primary" in set(macro["analysis_scope"]) else macro
            if not plot.empty:
                fig, ax = plt.subplots(figsize=(6.5, 4.5))
                for method, group in plot.groupby("method"):
                    ax.step(group["coverage"], group["risk"], where="post", label=str(method))
                ax.set_xlabel("Actionability coverage")
                ax.set_ylabel("Non-actionable recommendation risk")
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.legend()
                fig.tight_layout()
                pdf = figure_dir / "actionability_risk_coverage.pdf"
                png = figure_dir / "actionability_risk_coverage.png"
                fig.savefig(pdf)
                fig.savefig(png, dpi=200)
                plt.close(fig)
                generated.extend([pdf, png])
    return generated
