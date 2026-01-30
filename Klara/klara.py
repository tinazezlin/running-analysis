import pandas as pd
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt


from Klara.functions import read_runs_sheet

# STEP 1:
# ================================ POTI VSEH ŽELENIH .FIT DATOTEK =================================
# Load all .fit files
fit_dir = Path("Klara/Activity")
fit_files = sorted(fit_dir.glob("*.fit"))

# Load easy runs dates (normalized same way as threshold)
easy_path = Path("Klara/Easy.ods")
easy_run = read_runs_sheet(easy_path, default_run_type="easy")
if easy_run.empty:
    print("No easy runs metadata found at Klara/Easy.ods")
else:
    print(f"Loaded easy runs metadata ({len(easy_run)} rows) from Klara/Easy.ods")

# Optional: read threshold runs (same normalized function)
threshold_path = Path("Klara/TH.ods")
threshold_df = read_runs_sheet(threshold_path, default_run_type="TH")
if threshold_df.empty:
    print("No threshold metadata file found at Klara/TH.ods; continuing with easy runs only")
else:
    print(f"Loaded threshold metadata ({len(threshold_df)} rows) from {threshold_path}")


# Izvlečemo tudi uro dejavnosti (zaradi dnevov, kjer obstaja več fit datotek na isti dan)
fit_meta = []

for f in fit_files:
    try:
        fit_dt = datetime.strptime(f.name[:19], "%Y-%m-%d-%H-%M-%S")
        fit_meta.append({
            "fit_path": f,
            "fit_date": fit_dt.date(),
            "fit_hour": fit_dt.hour,     # hour part
            "fit_name": f.name
        })
    except ValueError:
        print(f"Skipping (bad name): {f.name}")

fit_df = pd.DataFrame(fit_meta)

# Merge easy runs with fit files on date and hour
matched_easy = easy_run.merge(
    fit_df,
    left_on=["date", "h"],
    right_on=["fit_date", "fit_hour"],
    how="left"
)
matched_easy

matched_TH = threshold_df.merge(
    fit_df,
    left_on=["date", "h"],
    right_on=["fit_date", "fit_hour"],
    how="left"
)
matched_TH



# STEP 2:
# ================================= FUNKCIJA ZA BRANJE .FIT DATOTEK =================================
from Klara.functions import build_runs_data


# Build runs_data using the helper function
runs_data = build_runs_data(matched_easy)


runs_data_TH = build_runs_data(matched_TH)

# ================================= ANALYSIS ==========================================================

#from .functions import plot_pace_each_run, compute_per_run_stats, format_per_run_for_report
from Klara.functions import plot_pace_each_run, compute_per_run_stats, compute_per_threshold_run_stats, format_per_run_for_report, add_flags, plot_pace_vs_hr_by_distance, plot_hr_drift_over_time, plot_pace_vs_hr_threshold, plot_hr_drift_over_threshold_runs


# ------------------ CACHE / ANALYSIS CONTROL ------------------
# You can toggle these to avoid re-parsing FIT files every run.
CACHE_DIR = Path("Klara/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_CSV = CACHE_DIR / "clean_df_easy.csv"
CLEAN_TH_CSV = CACHE_DIR / "clean_df_TH.csv"
USE_CACHE = True   # if True and CSVs exist, load clean_df(s) from CSV
SAVE_CACHE = True  # if True, save computed clean_df(s) to CSV

# Control overwriting existing cache files
# If True -> force recompute and overwrite existing cache when saving
REWRITE_EASY = False
REWRITE_TH = False

clean_df = None
clean_df_TH = None

if USE_CACHE:
    # Load easy runs cache only if file exists and rewrite not requested
    if CLEAN_CSV.exists() and not REWRITE_EASY:
        print(f"Loading cached clean_df from {CLEAN_CSV}")
        try:
            clean_df = pd.read_csv(CLEAN_CSV, parse_dates=["timestamp", "run_date"])
        except Exception:
            clean_df = pd.read_csv(CLEAN_CSV)
    else:
        if CLEAN_CSV.exists():
            print(f"Not loading {CLEAN_CSV} because REWRITE_EASY={REWRITE_EASY}; will rebuild")
        else:
            print(f"No cached easy CSV at {CLEAN_CSV}; will build clean_df from runs_data")

    # Load TH runs cache only if file exists and rewrite not requested
    if CLEAN_TH_CSV.exists() and not REWRITE_TH:
        print(f"Loading cached TH clean_df from {CLEAN_TH_CSV}")
        try:
            clean_df_TH = pd.read_csv(CLEAN_TH_CSV, parse_dates=["timestamp", "run_date"])
        except Exception:
            clean_df_TH = pd.read_csv(CLEAN_TH_CSV)
    else:
        if CLEAN_TH_CSV.exists():
            print(f"Not loading {CLEAN_TH_CSV} because REWRITE_TH={REWRITE_TH}; will rebuild")
        else:
            print(f"No cached TH CSV at {CLEAN_TH_CSV}; will build clean_df_TH from runs_data_TH")
else:
    print("USE_CACHE=False -> forcing rebuild of clean_df(s)")
    clean_df = None
    clean_df_TH = None
    

if clean_df is None or clean_df_TH is None:
    # Build records from runs_data (this is the expensive step)
    all_records = []
    all_records_TH = []
    for date, run in runs_data.items():
        df = run["records"].copy()
        df["run_date"] = date
        all_records.append(df)
        
    for date, run in runs_data_TH.items():
        df = run["records"].copy()
        df["run_date"] = date
        all_records_TH.append(df)
        
    if clean_df is None and not all_records:
        raise RuntimeError("No run records were found in runs_data; cannot continue analysis.")

    if clean_df_TH is None and not all_records_TH:
        raise RuntimeError("No run records were found in runs_data_TH; cannot continue analysis.")

    if clean_df is None:
        all_df = pd.concat(all_records, ignore_index=True)

        # Quick stats before cleaning
        print("Overall (raw) means:", all_df[["pace", "speed", "heart_rate"]].mean())
        print("Overall (raw) std:", all_df[["pace", "speed", "heart_rate"]].std())

        # Cleaning: remove outliers / invalid values
        clean_df = all_df[
            (all_df["pace"].notna()) &
            (all_df["pace"] > 2.5) &        # faster than ~2:30/km → likely spike
            (all_df["pace"] < 7)           # slower than 7:00/km → walking / pause
        ]

        # Quick stats after cleaning
        print("Overall (cleaned) means:\n", clean_df[["pace", "speed", "heart_rate"]].mean())
        print("Overall (cleaned) std:\n", clean_df[["pace", "speed", "heart_rate"]].std())

        # Save easy cache only if requested and (file missing or rewrite enabled)
        if SAVE_CACHE:
            if (not CLEAN_CSV.exists()) or REWRITE_EASY:
                try:
                    clean_df.to_csv(CLEAN_CSV, index=False)
                    print(f"Saved cleaned dataframe to {CLEAN_CSV}")
                except Exception as e:
                    print(f"Failed to save clean_df to {CLEAN_CSV}: {e}")
            else:
                print(f"{CLEAN_CSV} exists and REWRITE_EASY=False -> not overwriting")
                
    if clean_df_TH is None:
        all_df_TH = pd.concat(all_records_TH, ignore_index=True)

        # Quick stats before cleaning (TH)
        print("Overall TH (raw) means:", all_df_TH[["pace", "speed", "heart_rate"]].mean())
        print("Overall TH (raw) std:", all_df_TH[["pace", "speed", "heart_rate"]].std())

        # Cleaning TH: similar rules (can be adjusted separately if needed)
        clean_df_TH = all_df_TH[
            (all_df_TH["pace"].notna()) &
            (all_df_TH["pace"] > 2.5) &
            (all_df_TH["pace"] < 5)
        ]

        # Quick stats after cleaning (TH)
        print("Overall TH (cleaned) means:\n", clean_df_TH[["pace", "speed", "heart_rate"]].mean())
        print("Overall TH (cleaned) std:\n", clean_df_TH[["pace", "speed", "heart_rate"]].std())
        
        # Save TH cache only if requested and (file missing or rewrite enabled)
        if SAVE_CACHE:
            if (not CLEAN_TH_CSV.exists()) or REWRITE_TH:
                try:
                    clean_df_TH.to_csv(CLEAN_TH_CSV, index=False)
                    print(f"Saved TH cleaned dataframe to {CLEAN_TH_CSV}")
                except Exception as e:
                    print(f"Failed to save clean_df_TH to {CLEAN_TH_CSV}: {e}")
            else:
                print(f"{CLEAN_TH_CSV} exists and REWRITE_TH=False -> not overwriting")



# ------------------ PER RUN STATISTICS ------------------
per_run = compute_per_run_stats(clean_df)

# Minimal common distance across runs (for normalization)
common_dist = clean_df.groupby("run_date")["distance"].max().min()
norm_df = clean_df[clean_df["distance"] <= common_dist]

per_min_run = compute_per_run_stats(norm_df)

coach_table = format_per_run_for_report(per_run)
coach_table_flagged = add_flags(coach_table)

# TH runs
per_run_TH = compute_per_threshold_run_stats(clean_df_TH)
coach_table_TH = format_per_run_for_report(per_run_TH)
coach_table_flagged_TH = add_flags(coach_table_TH)




# ================================ PLOTS ================================================

# Pace vs HR by distance    
plot_pace_vs_hr_by_distance(per_run, long_run_km=15, poly_degree=2)
plot_pace_vs_hr_by_distance(per_min_run, long_run_km=15, poly_degree=2)

plot_pace_vs_hr_threshold(per_run_TH)


plt.figure()
plt.scatter(per_run["total_dist"] / 1000, per_run["hr_drift"])
plt.xlabel("Distance (km)")
plt.ylabel("HR drift (bpm)")
plt.title("HR drift vs Distance")
plt.axhline(8)  # danger line
plt.show()

plt.figure()
plt.scatter(per_run["std_pace"] * 60, per_run["std_hr"])
plt.xlabel("Pace variability (sec)")
plt.ylabel("HR variability (bpm)")
plt.title("Pace vs HR variability")
plt.show()

plt.figure()
plt.plot(per_run.index, per_run["hr_drift"], marker="o")
plt.axhline(8)
plt.ylabel("HR drift (bpm)")
plt.title("HR drift per run")
plt.xticks(rotation=45)
plt.show()


plot_hr_drift_over_time(per_run)
plot_hr_drift_over_time(per_min_run)

plot_hr_drift_over_threshold_runs(per_run_TH)




#=============================== REPORT ============================================
from Klara.report import create_coach_report

create_coach_report(clean_df, save_dir="Klara/reports", long_run_km=15, poly_degree=2)


print(clean_df_TH['run_date'].head())
print("dtype:", clean_df_TH['run_date'].dtype)