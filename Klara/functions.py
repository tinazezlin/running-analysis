import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from garmin_fit_sdk import Decoder, Stream
from datetime import timedelta
import re
from pathlib import Path


def read_runs_sheet(path, default_run_type=None):
    """
    Read a run metadata sheet (ods/xlsx/csv). Normalize:
      - date -> datetime.date
      - h -> int (hour)
      - laps_to_keep -> column exists
      - run_type -> set to default_run_type if provided and missing
    Returns empty DataFrame if file missing.
    """
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_excel(p)
    # normalize date column
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.date
    # ensure hour column
    if "h" in df.columns:
        df["h"] = df["h"].astype(int)
    else:
        df["h"] = 0
    # ensure laps_to_keep exists
    if "laps_to_keep" not in df.columns:
        df["laps_to_keep"] = pd.NA
    # ensure run_type exists
    if default_run_type is not None and "run_type" not in df.columns:
        df["run_type"] = default_run_type
    return df



def plot_pace_each_run(all_records, x='distance', save_dir=None, figsize=(10, 4), dpi=150, show=True):
    """
    Create a separate plot for each run in all_records.

    Parameters
    ----------
    all_records : list[pd.DataFrame]
        List of per-run DataFrames (each should have 'pace' and 'run_date' or another id).
    x : {'distance', 'time', 'index'}
        X axis to plot against.
    save_dir : str | Path | None
        If provided, save each plot as PNG into this directory. If None, show plots interactively.
    figsize : tuple
        Figure size for each plot.
    dpi : int
        Save resolution when saving files.
    show : bool
        If True and save_dir is None, call plt.show() for each plot.
    """
    import matplotlib.dates as mdates
    from pathlib import Path

    out_dir = Path(save_dir) if save_dir is not None else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    for i, df in enumerate(all_records):
        if df is None or df.empty:
            continue
        if "pace" not in df.columns or df["pace"].dropna().empty:
            continue

        if x == "distance":
            xv = df.get("distance")
            xlabel = "Distance (m)"
        elif x == "time":
            xv = pd.to_datetime(df.get("timestamp"))
            xlabel = "Time"
        else:
            xv = df.index
            xlabel = "Index"

        label = f"run_{i}"
        if "run_date" in df.columns:
            try:
                label = str(df["run_date"].iloc[0])
            except Exception:
                pass

        plt.figure(figsize=figsize)
        plt.plot(xv, df["pace"], linewidth=1)
        plt.xlabel(xlabel)
        plt.ylabel("Pace (min/km)")
        plt.title(f"Pace — {label}")
        plt.grid(True)

        if x == "time":
            plt.gcf().autofmt_xdate()
            ax = plt.gca()
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))

        if out_dir:
            safe_name = label.replace(" ", "_").replace(":", "-")
            fname = out_dir / f"{safe_name}.png"
            plt.savefig(fname, dpi=dpi, bbox_inches="tight")
            plt.close()
        else:
            if show:
                plt.show()
            else:
                plt.close()


def compute_per_run_stats(clean_df, date_col="run_date", distance_col="distance"):
    """
    Compute per-run summary statistics from clean_df.

    Returns
    -------
    per_run : pd.DataFrame
        Aggregated per-run statistics (avg_pace, std_pace, avg_hr, std_hr, avg_speed, total_dist).
        Also contains 'pace_hr_corr' and 'hr_drift'.
    common_dist : float
        Minimum of per-run total distances (used for normalization).
    norm_df : pd.DataFrame
        Subset of clean_df trimmed to common_dist (distance <= common_dist).
    """
    if clean_df is None or clean_df.empty:
        return pd.DataFrame(), 0.0, pd.DataFrame()
    
    # Izračunamo povprečje in std za vsak tek posebej
    per_run = (
        clean_df
        .groupby(date_col)
        .agg(
            avg_pace=("pace", "mean"),
            std_pace=("pace", "std"),
            avg_hr=("heart_rate", "mean"),
            std_hr=("heart_rate", "std"),
            avg_speed=("speed", "mean"),
            total_dist=(distance_col, "max")
        )
        .sort_index()
    )

    # Correlation between pace and heart rate within each run
    per_run["pace_hr_corr"] = (
        clean_df
        .groupby(date_col)
        .apply(lambda df: df["pace"].corr(df["heart_rate"]))
    )

    # Izračunamo HR drift za vsak tek posebej (razlika med povprečjem HR v drugi in prvi polovici teka)
    # Pozitivna vrednost pomeni, da se je HR v drugi polovici teka povečal
    def hr_drift(df):
        half_dist = df[distance_col].max() / 2
        hr_first = df[df[distance_col] <= half_dist]["heart_rate"].mean()
        hr_second = df[df[distance_col] > half_dist]["heart_rate"].mean()
        return hr_second - hr_first

    per_run["hr_drift"] = clean_df.groupby(date_col).apply(hr_drift)

    return per_run


def compute_per_threshold_run_stats(th_df, date_col="run_date"):
    """
    Compute per-threshold-run summary statistics.

    Assumes th_df contains ONLY threshold interval records.
    """
    if th_df is None or th_df.empty:
        return pd.DataFrame()

    def per_run_stats(df):
        df = df.sort_values("timestamp")

        # duration
        t_start = df["timestamp"].iloc[0]
        t_end = df["timestamp"].iloc[-1]
        total_time_s = (t_end - t_start).total_seconds()

        # distance (robust to resets)
        dist_diff = df["distance"].diff().clip(lower=0)
        total_dist_m = dist_diff.sum()

        # HR drift by time halves
        half_time = t_start + (t_end - t_start) / 2
        hr_first = df[df["timestamp"] <= half_time]["heart_rate"].mean()
        hr_second = df[df["timestamp"] > half_time]["heart_rate"].mean()
        hr_drift = hr_second - hr_first

        return pd.Series({
            "avg_pace": df["pace"].mean(),
            "std_pace": df["pace"].std(),
            "avg_hr": df["heart_rate"].mean(),
            "std_hr": df["heart_rate"].std(),
            "pace_hr_corr": df["pace"].corr(df["heart_rate"]),
            "total_time_s": total_time_s,
            "total_dist_m": total_dist_m,
            "hr_drift": hr_drift,
        })

    per_th = (
        th_df
        .groupby(date_col)
        .apply(per_run_stats)
        .sort_index()
    )

    return per_th


def pace_to_minsec(pace):
    if pd.isna(pace):
        return None
    minutes = int(pace)
    seconds = int(round((pace - minutes) * 60))
    if seconds == 60:
        minutes += 1
        seconds = 0
    return f"{minutes}:{seconds:02d}"

def format_per_run_for_report(per_run, run_type="auto"):
    """
    Format a per-run summary DataFrame for coach reporting.

    This function is flexible and supports both standard per-run outputs
    (from `compute_per_run_stats`) and threshold-run summaries
    (from `compute_per_threshold_run_stats`). It will auto-detect which
    fields are present and adapt the output.

    Parameters
    ----------
    per_run : pd.DataFrame
        DataFrame indexed by run date containing per-run statistics.
    run_type : {'auto', 'easy', 'th'}
        If 'auto' the function will infer by checking column names.

    Returns
    -------
    pd.DataFrame
        Formatted table with columns useful for coaches.
    """
    report = per_run.copy()

    # detect available distance column
    if "total_dist" in report.columns:
        dist_m = report["total_dist"]
    elif "total_dist_m" in report.columns:
        dist_m = report["total_dist_m"]
    elif "total_interval_dist_km" in report.columns:
        # already in km
        dist_km = report["total_interval_dist_km"]
        report["Distance (km)"] = dist_km.round(2)
        dist_m = None
    else:
        dist_m = None

    # Pace formatting (avg_pace expected in minutes/km)
    if "avg_pace" in report.columns:
        report["Avg pace (min/km)"] = report["avg_pace"].apply(pace_to_minsec)
    else:
        report["Avg pace (min/km)"] = None

    # Pace variability
    if "std_pace" in report.columns:
        report["Pace variability (sec)"] = (report["std_pace"] * 60).round(0)
    else:
        report["Pace variability (sec)"] = None

    # HR
    if "avg_hr" in report.columns:
        # use pandas nullable integer to avoid crashes on NaN
        try:
            report["Avg HR (bpm)"] = report["avg_hr"].round(0).astype("Int64")
        except Exception:
            report["Avg HR (bpm)"] = report["avg_hr"].round(0)
    else:
        report["Avg HR (bpm)"] = None

    if "std_hr" in report.columns:
        report["HR variability (bpm)"] = report["std_hr"].round(1)
    else:
        report["HR variability (bpm)"] = None

    if "hr_drift" in report.columns:
        report["HR drift (bpm)"] = report["hr_drift"].round(1)
    else:
        report["HR drift (bpm)"] = None

    # Distance: prefer already computed Distance (km) else convert from meters
    if "Distance (km)" not in report.columns:
        if dist_m is not None:
            report["Distance (km)"] = (dist_m / 1000).round(2)
        else:
            report["Distance (km)"] = None

    # Optional: simplify correlation
    if "pace_hr_corr" in report.columns:
        report["Pace–HR link"] = report["pace_hr_corr"].round(2)
    else:
        report["Pace–HR link"] = None

    # Select and order columns for report
    cols = [
        "Distance (km)",
        "Avg pace (min/km)",
        "Pace variability (sec)",
        "Avg HR (bpm)",
        "HR variability (bpm)",
        "HR drift (bpm)",
        "Pace–HR link"
    ]

    # Keep only those that exist to avoid KeyErrors
    existing = [c for c in cols if c in report.columns]
    return report[existing]

def add_flags(df):
    df = df.copy()
    df["Flag"] = ""

    df.loc[df["HR drift (bpm)"] > 8, "Flag"] += "High HR drift; "
    df.loc[df["Pace variability (sec)"] > 30, "Flag"] += "Unstable pace; "
    df.loc[df["Avg HR (bpm)"] > 150, "Flag"] += "High intensity; "

    return df


def plot_pace_vs_hr_by_distance(per_run, long_run_km=15, poly_degree=2):
    distances_km = per_run["total_dist"] / 1000

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    # Scatter plot
    scatter = ax.scatter(
        per_run["avg_pace"],
        per_run["avg_hr"],
        c=distances_km,
        s=70,
        alpha=0.85
    )

    # Highlight long runs
    long_runs = distances_km >= long_run_km
    ax.scatter(
        per_run.loc[long_runs, "avg_pace"],
        per_run.loc[long_runs, "avg_hr"],
        s=110,
        facecolors="none",
        edgecolors="black",
        linewidths=1.5,
        label=f"Long runs (≥ {long_run_km} km)"
    )

    z = np.polyfit(per_run["avg_pace"], per_run["avg_hr"], poly_degree)
    p = np.poly1d(z)

    x_vals = np.linspace(
        per_run["avg_pace"].min(),
        per_run["avg_pace"].max(),
        100
    )

    ax.plot(
        x_vals,
        p(x_vals),
        linestyle="--",
        linewidth=2,
        alpha=0.5,
        label="Trend (pace–HR)"
    )

    # Labels and formatting
    ax.set_xlabel("Average pace (min/km)")
    ax.set_ylabel("Average heart rate (bpm)")
    ax.set_title("Running efficiency: Pace vs HR")

    ax.invert_xaxis()
    ax.grid(True, linestyle="--", alpha=0.4)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Run distance (km)")

    ax.legend()
    plt.tight_layout()
    plt.show()
    
    
def plot_pace_vs_hr_threshold(per_th):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    ax.scatter(
        per_th["avg_pace"],
        per_th["avg_hr"],
        s=80,
        alpha=0.85
    )

    # Linear trend is sufficient for threshold
    z = np.polyfit(per_th["avg_pace"], per_th["avg_hr"], 1)
    p = np.poly1d(z)

    x_vals = np.linspace(
        per_th["avg_pace"].min(),
        per_th["avg_pace"].max(),
        100
    )

    ax.plot(
        x_vals,
        p(x_vals),
        linestyle="--",
        linewidth=2,
        alpha=0.6,
        label="Trend (pace–HR)"
    )

    ax.set_xlabel("Average pace (min/km)")
    ax.set_ylabel("Average heart rate (bpm)")
    ax.set_title("Threshold runs: Pace vs Heart Rate")

    ax.invert_xaxis()
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.show()

    
    
def plot_hr_drift_over_time(per_run):
    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.plot(
        per_run.index,
        per_run["hr_drift"],
        marker="o",
        linewidth=2
    )

    # Reference lines
    ax.axhline(0, linestyle="--", alpha=0.6)
    ax.axhline(8, linestyle="--", alpha=0.6)
    ax.text(
        per_run.index[0],
        8.2,
        "Fatigue threshold (~8 bpm)",
        fontsize=9,
        alpha=0.8
    )

    ax.set_ylabel("HR drift (bpm)")
    ax.set_xlabel("Run date")
    ax.set_title("Heart rate drift across runs")

    ax.grid(True, linestyle="--", alpha=0.4)
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()
    

def plot_hr_drift_over_threshold_runs(per_th, drift_limit=6):
    """
    Plot HR drift over threshold runs.
    Annotates duration (minutes) for runs with excessive HR drift.
    """

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.plot(
        per_th.index,
        per_th["hr_drift"],
        marker="o",
        linewidth=2
    )

    # Reference lines
    ax.axhline(0, linestyle="--", alpha=0.6)
    ax.axhline(drift_limit, linestyle="--", alpha=0.6)

    ax.text(
        per_th.index[0],
        drift_limit + 0.2,
        f"Upper acceptable TH drift (~{drift_limit} bpm)",
        fontsize=9,
        alpha=0.8
    )

    # Annotate problematic runs with duration (minutes)
    bad_runs = per_th["hr_drift"] > drift_limit
    for date, row in per_th[bad_runs].iterrows():
        duration_min = row["total_time_s"] / 60
        ax.annotate(
            f"{duration_min:.0f} min",
            (date, row["hr_drift"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9
        )

    ax.set_ylabel("HR drift (bpm)")
    ax.set_xlabel("Run date")
    ax.set_title("Threshold runs: Heart rate drift")

    ax.grid(True, linestyle="--", alpha=0.4)
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()

    
    
def build_runs_data(matched):
    """Build the runs_data dictionary from the merged `matched` DataFrame.

    Parameters
    ----------
    matched : pd.DataFrame
        DataFrame resulting from merging run metadata with fit file metadata. Must
        contain columns: 'fit_path', 'date' and optionally 'laps_to_keep'.

    Returns
    -------
    dict
        Mapping date -> {fit_name, records (DataFrame), laps (DataFrame), laps_kept, max_distance_m}
    """
    runs = {}

    for idx, row in matched.iterrows():
        fit_path = row["fit_path"]
        date = row["date"]
        laps_to_keep = row.get("laps_to_keep")

        # skip rows without a path
        if pd.isna(fit_path):
            print(f"Skipping row {idx} — no fit path")
            continue

        print(f"Processing {fit_path.name} ...")

        # Decode FIT file
        stream = Stream.from_file(str(fit_path))
        decoder = Decoder(stream)
        messages, errors = decoder.read()

        if errors:
            print(f"Decoding errors in {fit_path.name}: {errors}")

        # Extract laps
        laps = messages.get("lap_mesgs", [])
        if not laps:
            print(f"No laps found in {fit_path.name}")
            continue
        # Determine run_type and choose kept laps
        run_type = row.get("run_type") or row.get("type") or ""
        is_threshold = str(run_type).strip().upper() == "TH"

        # Interpret laps_to_keep:
        # - NaN -> keep all laps
        # - string with digits '4,5' -> list of lap numbers (1-based)
        # - numeric -> for TH: single lap index to include; for non-TH: keep first N laps
        if pd.notna(laps_to_keep):
            if isinstance(laps_to_keep, str) and any(ch.isdigit() for ch in laps_to_keep):
                parts = [p.strip() for p in re.split(r"[,;\s]+", laps_to_keep) if p.strip()]
                try:
                    indices = [int(p) for p in parts]
                    kept_laps = [laps[i - 1] for i in indices if 1 <= i <= len(laps)]
                    print("Kept laps", len(kept_laps), "on indices", indices)
                    if not kept_laps:
                        print(f"Warning: parsed laps_to_keep '{laps_to_keep}' did not match any laps in {fit_path.name}; keeping all laps.")
                        kept_laps = laps
                except Exception:
                    print(f"Unrecognized laps_to_keep '{laps_to_keep}' in {fit_path.name}; keeping all laps.")
                    kept_laps = laps
            else:
                try:
                    n = int(float(laps_to_keep))
                except Exception:
                    print(f"Unrecognized laps_to_keep '{laps_to_keep}' in {fit_path.name}; keeping all laps.")
                    kept_laps = laps
                else:
                    if is_threshold:
                        if 1 <= n <= len(laps):
                            kept_laps = [laps[n - 1]]
                        else:
                            print(f"Warning: requested lap {n} out of range (1..{len(laps)}) in {fit_path.name}; keeping all laps.")
                            kept_laps = laps
                    else:
                        # keep first n laps (existing behavior)
                        if n > len(laps):
                            print(f"Warning: laps_to_keep ({n}) > number of laps ({len(laps)}) in {fit_path.name}. Keeping all laps.")
                            kept_laps = laps
                        else:
                            kept_laps = laps[:n]
        else:
            kept_laps = laps

        # total distance covered by the kept laps (sanity / metadata)
        total_kept_distance = sum(l.get("total_distance", 0) for l in kept_laps)
        if not total_kept_distance or total_kept_distance <= 0:
            print(f"Invalid total_kept_distance in {fit_path.name}")
            continue

        # Build per-lap intervals (distance and time) for robust selection
        lap_intervals = []
        cum_dist = 0.0
        for lap in laps:
            lap_dist = lap.get("total_distance") or 0.0
            dist_start = cum_dist
            dist_end = cum_dist + lap_dist
            cum_dist = dist_end

            st = lap.get("start_time")
            end = None
            timer_secs = lap.get("total_timer_time") or lap.get("total_elapsed_time") or lap.get("total_time")
            if st is not None and timer_secs is not None:
                try:
                    end = st + timedelta(seconds=float(timer_secs))
                except Exception:
                    end = None
            if end is None:
                end = lap.get("timestamp") or lap.get("end_time")

            lap_intervals.append({
                "dist_start": dist_start,
                "dist_end": dist_end,
                "time_start": st,
                "time_end": end,
            })

        # Map kept_laps to indices (1st occurrence)
        kept_indices = []
        for k in kept_laps:
            try:
                kept_indices.append(laps.index(k))
            except ValueError:
                # fallback: try matching by start_time if available
                matched_idx = None
                k_st = k.get("start_time")
                if k_st is not None:
                    for i, lap in enumerate(laps):
                        if lap.get("start_time") == k_st:
                            matched_idx = i
                            break
                if matched_idx is not None:
                    kept_indices.append(matched_idx)
        if not kept_indices:
            print(f"Couldn't determine kept lap indices for {fit_path.name}; skipping")
            continue

        # Non-threshold (easy) runs: use distance cutoff up to last kept lap end
        if not is_threshold:
            last_idx = max(kept_indices)
            cutoff_end_dist = lap_intervals[last_idx]["dist_end"]

            records = []
            for record in messages.get("record_mesgs", []):
                dist = record.get("distance")
                if dist is None or dist > cutoff_end_dist:
                    continue
                speed = record.get("enhanced_speed")
                pace_min_km = (1 / speed * 1000 / 60) if speed else None
                records.append({
                    "timestamp": record.get("timestamp"),
                    "distance": dist,
                    "heart_rate": record.get("heart_rate"),
                    "speed": speed,
                    "pace": pace_min_km,
                    "cadence": record.get("cadence"),
                    "altitude": record.get("enhanced_altitude")
                })
        else:
            # Threshold runs: include records that fall into any kept lap interval
            records = []
            for record in messages.get("record_mesgs", []):
                include = False
                ts = record.get("timestamp")
                dist = record.get("distance")
                for idx in kept_indices:
                    iv = lap_intervals[idx]
                    # Prefer time if both sides available
                    if iv["time_start"] is not None and iv["time_end"] is not None and ts is not None:
                        if iv["time_start"] <= ts <= iv["time_end"]:
                            include = True
                            break
                    elif dist is not None:
                        if iv["dist_start"] <= dist <= iv["dist_end"]:
                            include = True
                            break
                if not include:
                    continue
                speed = record.get("enhanced_speed")
                pace_min_km = (1 / speed * 1000 / 60) if speed else None
                records.append({
                    "timestamp": record.get("timestamp"),
                    "distance": record.get("distance"),
                    "heart_rate": record.get("heart_rate"),
                    "speed": speed,
                    "pace": pace_min_km,
                    "cadence": record.get("cadence"),
                    "altitude": record.get("enhanced_altitude")
                })

        if not records:
            print(f"No usable record messages in {fit_path.name}")
            continue

        df_records = pd.DataFrame(records)

        # Lap-level summary
        lap_list = []
        for lap in kept_laps:
            lap_list.append({
                "start_time": lap.get("start_time"),
                "end_time": lap.get("timestamp"),
                "total_distance": lap.get("total_distance"),
                "avg_speed": lap.get("avg_speed"),
                "max_speed": lap.get("max_speed"),
                "avg_heart_rate": lap.get("avg_heart_rate"),
                "max_heart_rate": lap.get("max_heart_rate"),
                "avg_cadence": lap.get("avg_cadence"),
                "max_cadence": lap.get("max_cadence"),
                "lap_trigger": lap.get("lap_trigger"),
                "intensity": lap.get("intensity")
            })

        df_laps = pd.DataFrame(lap_list)

        runs[date] = {
            "fit_name": fit_path.name,
            "records": df_records,
            "laps": df_laps,
            "laps_kept": len(kept_laps),
            "max_distance_m": total_kept_distance,
        }

    print(f"\nProcessed {len(runs)} runs successfully")
    return runs