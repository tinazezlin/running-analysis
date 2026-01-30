
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from Klara.functions import compute_per_run_stats, format_per_run_for_report, add_flags, plot_pace_vs_hr_by_distance, plot_hr_drift_over_time
import textwrap



def create_coach_report(clean_df, save_dir="Klara/reports", long_run_km=15, poly_degree=2):
    """
    Produce a coach report PDF (and CSV) from clean_df.

    The report includes:
    - overall mean and std for pace/speed/heart_rate
    - flagged coach table (CSV + table page in PDF)
    - plots: pace_vs_hr (per_run and per_min_run) and HR drift over time
    """
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)

    # compute per-run stats and normalized version
    per_run  = compute_per_run_stats(clean_df)
    
    common_dist = (
        clean_df.groupby("run_date")["distance"].max().min()
    )   

    norm_df = clean_df[clean_df["distance"] <= common_dist]

    per_min_run = compute_per_run_stats(norm_df)

    # overall summary
    overall_mean = clean_df[["pace", "speed", "heart_rate"]].mean()
    overall_std = clean_df[["pace", "speed", "heart_rate"]].std()
    
    # normalmazed overall summary
    overall_mean_norm = norm_df[["pace", "speed", "heart_rate"]].mean()
    overall_std_norm = norm_df[["pace", "speed", "heart_rate"]].std()
    
    def _fmt_minsec(min_per_km):
        if pd.isna(min_per_km):
            return "N/A"
        total_sec = int(round(min_per_km * 60))
        m = total_sec // 60
        s = total_sec % 60
        return f"{m}:{s:02d} min/km"

    pace_mean_str = _fmt_minsec(overall_mean["pace"])
    pace_mean_norm_str = _fmt_minsec(overall_mean_norm["pace"])

    # coach table
    coach_table = format_per_run_for_report(per_run)
    coach_table_flagged = add_flags(coach_table)

    # save CSV
    csv_path = out / "coach_table_flagged.csv"
    coach_table_flagged.to_csv(csv_path, index=True)

    # create PDF
    pdf_path = out / "coach_report.pdf"
    with PdfPages(pdf_path) as pdf:
        # 1) Summary page
        fig = plt.figure(figsize=(8.5, 11))
        # Build paragraphs and wrap each to a reasonable width so text fits on a single PDF page
        paragraphs = [
            "Coach report",
            "",
            "Overall means (ALL data):",
            f" - pace: {pace_mean_str}",
            f" - heart_rate: {overall_mean['heart_rate']:.1f} bpm",
            "",
            "Overall std = standard deviation (ALL data):",
            f" - pace: {overall_std['pace']*60:.2f} sec/km",
            f" - heart_rate: {overall_std['heart_rate']:.2f} bpm",
            "",
            f"Overall means (normalized to {common_dist/1000:.1f} km):",
            f" - pace: {pace_mean_norm_str}",
            f" - heart_rate: {overall_mean_norm['heart_rate']:.1f} bpm",
            "",
            f"Overall std (normalized to {common_dist/1000:.1f} km):",
            f" - pace: {overall_std_norm['pace']*60:.2f} sec/km",
            f" - heart_rate: {overall_std_norm['heart_rate']:.2f} bpm",
            "",
            f"Common distance used for normalization: {common_dist/1000:.1f} km",
            "",
            "METRIC DEFINITIONS (how values are computed in the table on the next page):",
            "Distance (km): Total run distance.",
            "Avg pace (min/km): Mean of all recorded pace values during the run.",
            "Pace variability (sec): Standard deviation of pace values within the run. Higher values indicate more variable pacing (intervals, hills, fatigue, or terrain changes).",
            "Avg HR (bpm): Mean of all recorded heart rate values during the run.",
            "HR variability (bpm): Standard deviation of heart rate values within the run. Reflects fluctuations in effort and physiological response during the run.",
            "Pace–HR link: Pearson correlation coefficient between pace and heart rate within the run. Positive values indicate heart rate increases as pace slows; negative values may indicate fatigue, cardiac drift, or pacing irregularities.",
            "HR drift (bpm): Difference between average heart rate in the second half of the run and the first half of the run, where halves are defined by distance (not time).",
            "Note: All statistics are computed independently for each run date. Distance-normalized results are calculated by truncating all runs to the same minimum distance before recomputing these metrics."
        ]
        wrapped = []
        for p in paragraphs:
            if p == "":
                wrapped.append("") 
            else:
                wrapped.append(textwrap.fill(p, width=90))
        txt = "\n\n".join(wrapped)

        # Reduce font size and widen text area so whole summary fits on one page
        fig.subplots_adjust(top=0.985, left=0.025, right=0.975, bottom=0.03)
        fig.text(0.01, 0.99, txt, va="top", fontsize=10, family="monospace")

        pdf.savefig(fig)
        plt.close(fig)

        # 2) Coach table page (render table) — reduce font and auto-set column widths so flags fit
        tbl_df = coach_table_flagged.reset_index()
        cols = tbl_df.columns.tolist()
        fig, ax = plt.subplots(figsize=(11, max(2, 0.25 * len(tbl_df))))
        ax.axis("off")
        table = ax.table(cellText=tbl_df.values, colLabels=cols, loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(6)
        try:
            table.auto_set_column_width(col=list(range(len(cols))))
        except Exception:
            pass
        table.scale(1, 1.0)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Helper that runs plotting functions without interactive popup and captures current figure
        def _call_and_save(plot_fn, *args, **kwargs):
            try:
                plt.ioff()
                plot_fn(*args, **kwargs)
                fig = plt.gcf()
                pdf.savefig(fig)
                plt.close(fig)
                plt.ion()
            except Exception as e:
                fig = plt.figure()
                fig.text(0.01, 0.99, f"Error plotting {plot_fn.__name__}: {e}", va="top")
                pdf.savefig(fig)
                plt.close(fig)

        # 3) plot_pace_vs_hr_by_distance (per_run)
        _call_and_save(plot_pace_vs_hr_by_distance, per_run, long_run_km=long_run_km, poly_degree=poly_degree, data_label="FULL RUN")

        # 4) plot_pace_vs_hr_by_distance (per_min_run)
        _call_and_save(plot_pace_vs_hr_by_distance, per_min_run, long_run_km=long_run_km, poly_degree=poly_degree, data_label=f"First {common_dist/1000:.1f} km")

        # 5) HR drift over time (per_run)
        _call_and_save(plot_hr_drift_over_time, per_run, data_label="FULL RUN")

        # 6) HR drift over time (per_min_run)
        _call_and_save(plot_hr_drift_over_time, per_min_run, data_label=f"First {common_dist/1000:.1f} km")

    print(f"Coach report written to: {pdf_path} and table CSV: {csv_path}")
    
    
    