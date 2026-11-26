from itertools import combinations
from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew, spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller

# Optional progress bar support; falls back cleanly to standard console progress reporting
try:
    from tqdm import tqdm as _tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ==============================================================================
# 1. Configuration Parameters
# ==============================================================================
CONFIG = {
    "input_dir": "./datasets_csv",  # Directory containing input CSV files
    "output_features_csv": "./zones_statistical_features.csv",  # Full feature & cluster table
    "output_selected_csv": "./selected_3_representative_zones.csv",  # Selected 3 diverse zones
    "output_distance_csv": "./selected_3_pairwise_distance_matrix.csv",  # Pairwise PCA distance matrix
    "output_pca_plot_png": "./pca_clusters_selected_zones.png",  # High-res PCA & distance figure
    "output_pca_plot_svg": "./pca_clusters_selected_zones.svg",  # Vector PCA & distance figure
    "time_col": None,  # Explicit timestamp column name; None enables automatic detection
    "n_clusters": 4,  # Number of hierarchical clusters for structural grouping
    "pca_variance_ratio": 0.90,  # Target cumulative explained variance retained by PCA
    "max_pca_components": 10,  # Upper cap on PCA components to limit curse of dimensionality
    "zero_eps": 1e-4,  # Threshold for near-zero per-unit renewable generation
    "adf_max_samples": 30000,  # Max subsample size for fast ADF stationarity evaluation
    "entropy_max_samples": 30000,  # Max subsample size for fast entropy estimation
    "progress_log_every_n_files": 1,  # Print status line every N files even when tqdm is active
    "random_seed": 42,  # Seed for reproducible sampling, PCA, and plotting
}


def format_duration(seconds: float) -> str:
    """Format elapsed or remaining duration in seconds as HH:MM:SS or MM:SS."""
    if not np.isfinite(seconds) or seconds < 0:
        return "--:--"
    total_sec = int(round(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class ProgressTracker:
    """Track overall pipeline stages, per-file progress, elapsed time, and ETA."""

    def __init__(self, total_stages: int) -> None:
        self.total_stages = total_stages
        self.current_stage = 0
        self.stage_name = ""
        self.pipeline_start = time.perf_counter()
        self.stage_start = self.pipeline_start

    def start_stage(self, stage_num: int, stage_name: str) -> None:
        """Mark the start of a major processing stage and print status."""
        self.current_stage = stage_num
        self.stage_name = stage_name
        self.stage_start = time.perf_counter()
        elapsed = self.stage_start - self.pipeline_start
        print(
            f"\n[Stage {stage_num}/{self.total_stages}] {stage_name} "
            f"| Elapsed: {format_duration(elapsed)}",
            flush=True,
        )

    def end_stage(self, extra_info: str = "") -> None:
        """Mark completion of the active stage with its execution duration."""
        stage_dur = time.perf_counter() - self.stage_start
        total_elapsed = time.perf_counter() - self.pipeline_start
        suffix = f" | {extra_info}" if extra_info else ""
        print(
            f"[Done {self.current_stage}/{self.total_stages}] {self.stage_name} "
            f"in {format_duration(stage_dur)} (Total elapsed: {format_duration(total_elapsed)}){suffix}",
            flush=True,
        )


def detect_and_set_datetime_index(df: pd.DataFrame, time_col: str | None) -> pd.DataFrame:
    """Detect the timestamp column, parse it to datetime, sort chronologically, and set as index."""
    candidate_cols: list[str] = []
    if time_col and time_col in df.columns:
        candidate_cols.append(time_col)

    for col in df.columns:
        lower = col.lower()
        if any(token in lower for token in ["time", "date", "stamp"]) and col not in candidate_cols:
            candidate_cols.append(col)

    if df.columns[0] not in candidate_cols:
        candidate_cols.append(df.columns[0])

    for col in candidate_cols:
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().mean() > 0.8:
            out = df.copy()
            out["_dt"] = parsed
            out = out.dropna(subset=["_dt"]).sort_values("_dt").set_index("_dt")
            out = out[~out.index.duplicated(keep="first")]
            return out

    raise ValueError(
        "No valid timestamp column found in CSV. Specify 'time_col' explicitly in CONFIG."
    )


def safe_corr(x: pd.Series, y: pd.Series, method: str = "pearson") -> float:
    """Compute Pearson or Spearman correlation safely while guarding against zero-variance series."""
    aligned = pd.concat([x, y], axis=1).dropna()
    if len(aligned) < 10:
        return np.nan
    s1, s2 = aligned.iloc[:, 0], aligned.iloc[:, 1]
    if s1.std() == 0 or s2.std() == 0:
        return 0.0
    if method == "pearson":
        val = s1.corr(s2, method="pearson")
        return float(val) if pd.notna(val) else 0.0
    if method == "spearman":
        val, _ = spearmanr(s1, s2)
        return float(val) if pd.notna(val) else 0.0
    return np.nan


def max_consecutive_run(mask: np.ndarray) -> int:
    """Return the maximum consecutive run length of True entries in a boolean array."""
    if mask.size == 0 or not np.any(mask):
        return 0
    padded = np.concatenate(([False], mask, [False]))
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    return int(np.max(ends - starts))


def mean_consecutive_run(mask: np.ndarray) -> float:
    """Return the mean run length of consecutive True entries in a boolean array."""
    if mask.size == 0 or not np.any(mask):
        return 0.0
    padded = np.concatenate(([False], mask, [False]))
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    lengths = ends - starts
    return float(np.mean(lengths)) if len(lengths) > 0 else 0.0


def compute_stationarity_and_entropy(
    s: pd.Series,
    prefix: str,
    adf_max_samples: int = 30000,
    entropy_max_samples: int = 30000,
    random_seed: int = 42,
) -> dict:
    """Compute ADF stationarity metrics and permutation/histogram entropy on a time series."""
    clean = s.dropna().to_numpy(dtype=float)
    metrics: dict[str, float] = {}
    if len(clean) < 50:
        return metrics

    rng = np.random.default_rng(random_seed)

    # 1. Augmented Dickey-Fuller (ADF) test on an evenly spaced subsample for runtime efficiency
    if len(clean) > adf_max_samples:
        step = max(1, len(clean) // adf_max_samples)
        adf_series = clean[::step][:adf_max_samples]
    else:
        adf_series = clean

    if np.std(adf_series) > 0:
        try:
            adf_stat, p_val, _, _, _, _ = adfuller(adf_series, autolag="AIC")
            metrics[f"{prefix}_adf_stat"] = float(adf_stat)
            metrics[f"{prefix}_adf_pvalue"] = float(p_val)
            metrics[f"{prefix}_is_stationary_5pct"] = float(p_val < 0.05)
        except Exception:
            metrics[f"{prefix}_adf_stat"] = np.nan
            metrics[f"{prefix}_adf_pvalue"] = np.nan
            metrics[f"{prefix}_is_stationary_5pct"] = np.nan
    else:
        metrics[f"{prefix}_adf_stat"] = 0.0
        metrics[f"{prefix}_adf_pvalue"] = 1.0
        metrics[f"{prefix}_is_stationary_5pct"] = 0.0

    # 2. Vectorized Order-3 Permutation Entropy (normalized to [0, 1] via log2(6))
    if len(clean) > entropy_max_samples:
        start_idx = int(rng.integers(0, len(clean) - entropy_max_samples))
        ent_arr = clean[start_idx : start_idx + entropy_max_samples]
    else:
        ent_arr = clean

    if len(ent_arr) >= 4 and np.std(ent_arr) > 0:
        w0 = ent_arr[:-2]
        w1 = ent_arr[1:-1]
        w2 = ent_arr[2:]
        c0 = (w0 > w1).astype(np.int8)
        c1 = (w0 > w2).astype(np.int8)
        c2 = (w1 > w2).astype(np.int8)
        pattern_codes = c0 * 4 + c1 * 2 + c2

        _, counts = np.unique(pattern_codes, return_counts=True)
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        perm_entropy = -np.sum(probs * np.log2(probs))
        metrics[f"{prefix}_perm_entropy_norm"] = float(perm_entropy / np.log2(6.0))
    else:
        metrics[f"{prefix}_perm_entropy_norm"] = 0.0

    # 3. Normalized Shannon Histogram Entropy (32 bins) measuring distributional spread/complexity
    if np.std(ent_arr) > 0:
        hist_counts, _ = np.histogram(ent_arr, bins=32)
        p_hist = hist_counts[hist_counts > 0] / hist_counts.sum()
        shannon_h = -np.sum(p_hist * np.log2(p_hist))
        metrics[f"{prefix}_hist_entropy_norm"] = float(shannon_h / np.log2(32.0))
    else:
        metrics[f"{prefix}_hist_entropy_norm"] = 0.0

    return metrics


def extract_power_series_stats(
    s: pd.Series,
    prefix: str,
    zero_eps: float = 1e-4,
    adf_max_samples: int = 30000,
    entropy_max_samples: int = 30000,
    random_seed: int = 42,
) -> dict:
    """Extract distribution, 1-minute ramp rate, zero/high run lengths, seasonality, ACF, stationarity, and entropy."""
    clean = s.dropna()
    stats: dict[str, float] = {}
    if len(clean) < 100:
        return stats

    vals = clean.to_numpy(dtype=float)
    stats[f"{prefix}_mean"] = float(np.mean(vals))
    stats[f"{prefix}_std"] = float(np.std(vals, ddof=1))
    stats[f"{prefix}_p05"] = float(np.percentile(vals, 5))
    stats[f"{prefix}_p50"] = float(np.percentile(vals, 50))
    stats[f"{prefix}_p95"] = float(np.percentile(vals, 95))
    stats[f"{prefix}_iqr"] = float(np.percentile(vals, 75) - np.percentile(vals, 25))
    stats[f"{prefix}_skew"] = float(skew(vals, bias=False)) if np.std(vals) > 0 else 0.0
    stats[f"{prefix}_kurtosis"] = float(kurtosis(vals, bias=False)) if np.std(vals) > 0 else 0.0

    # 1-minute ramp rate characteristics
    abs_diff_1m = s.diff().dropna().abs().to_numpy(dtype=float)
    if len(abs_diff_1m) > 0:
        stats[f"{prefix}_abs_ramp1m_mean"] = float(np.mean(abs_diff_1m))
        stats[f"{prefix}_abs_ramp1m_std"] = float(np.std(abs_diff_1m, ddof=1))
        stats[f"{prefix}_abs_ramp1m_p95"] = float(np.percentile(abs_diff_1m, 95))
        stats[f"{prefix}_abs_ramp1m_p99"] = float(np.percentile(abs_diff_1m, 99))
    else:
        stats[f"{prefix}_abs_ramp1m_mean"] = 0.0
        stats[f"{prefix}_abs_ramp1m_std"] = 0.0
        stats[f"{prefix}_abs_ramp1m_p95"] = 0.0
        stats[f"{prefix}_abs_ramp1m_p99"] = 0.0

    # Near-zero share and consecutive run durations (in 1-minute steps)
    near_zero_mask = s.fillna(np.inf).to_numpy(dtype=float) <= zero_eps
    stats[f"{prefix}_zero_share"] = float(np.mean(near_zero_mask))
    stats[f"{prefix}_max_zero_run_min"] = max_consecutive_run(near_zero_mask)
    stats[f"{prefix}_mean_zero_run_min"] = mean_consecutive_run(near_zero_mask)

    # High-output persistence above the 85th percentile
    high_thresh = np.percentile(vals, 85)
    high_mask = s.fillna(-np.inf).to_numpy(dtype=float) >= high_thresh
    stats[f"{prefix}_max_high_run_min"] = max_consecutive_run(high_mask)

    # Diurnal swing between daytime/evening peak hours and overnight trough hours
    hour_means = s.groupby(s.index.hour).mean()
    day_peak = float(hour_means.loc[10:20].max()) if len(hour_means) > 0 else np.nan
    night_trough = float(hour_means.loc[[0, 1, 2, 3, 4]].min()) if len(hour_means) > 0 else np.nan
    stats[f"{prefix}_diurnal_swing"] = (
        day_peak - night_trough if pd.notna(day_peak) and pd.notna(night_trough) else np.nan
    )

    # Seasonal contrast between summer (Jun-Aug) and winter (Dec-Feb)
    summer_mean = float(s[s.index.month.isin([6, 7, 8])].mean())
    winter_mean = float(s[s.index.month.isin([12, 1, 2])].mean())
    stats[f"{prefix}_summer_mean"] = summer_mean
    stats[f"{prefix}_winter_mean"] = winter_mean
    stats[f"{prefix}_summer_winter_diff"] = (
        summer_mean - winter_mean if pd.notna(summer_mean) and pd.notna(winter_mean) else np.nan
    )

    # Autocorrelation across short-term, hourly, and daily lags (1-minute resolution)
    for lag_min, tag in [(5, "lag5m"), (60, "lag1h"), (1440, "lag24h")]:
        if len(s) > lag_min + 10:
            lag_val = s.autocorr(lag=lag_min)
            stats[f"{prefix}_acf_{tag}"] = float(lag_val) if pd.notna(lag_val) else 0.0
        else:
            stats[f"{prefix}_acf_{tag}"] = 0.0

    # Inter-annual dispersion of yearly standard deviations
    yearly_stds = s.groupby(s.index.year).std().dropna()
    stats[f"{prefix}_yearly_std_dispersion"] = float(yearly_stds.std()) if len(yearly_stds) > 1 else 0.0

    # Stationarity and entropy features
    stats.update(
        compute_stationarity_and_entropy(
            s=s,
            prefix=prefix,
            adf_max_samples=adf_max_samples,
            entropy_max_samples=entropy_max_samples,
            random_seed=random_seed,
        )
    )

    return stats


def extract_weather_and_coupling_stats(df: pd.DataFrame) -> dict:
    """Extract meteorological summary statistics and physical cross-correlations with power series."""
    stats: dict[str, float] = {}
    weather_cols = [
        "Temperature",
        "Wind Speed",
        "GHI",
        "DNI",
        "DHI",
        "Dew Point",
        "Relative Humidity",
        "Solar Zenith Angle",
    ]

    for col in weather_cols:
        if col in df.columns:
            s = df[col].dropna()
            if len(s) > 0:
                clean_key = col.lower().replace(" ", "_")
                stats[f"wx_{clean_key}_mean"] = float(s.mean())
                stats[f"wx_{clean_key}_std"] = float(s.std(ddof=1))
                stats[f"wx_{clean_key}_p95"] = float(np.percentile(s, 95))

    # Direct-to-global irradiance ratio during sunlit periods (GHI > 20)
    if "DNI" in df.columns and "GHI" in df.columns:
        mask = df["GHI"] > 20.0
        if mask.sum() > 10:
            ratio = (df.loc[mask, "DNI"] / df.loc[mask, "GHI"]).clip(0.0, 2.0)
            stats["wx_dni_to_ghi_ratio_mean"] = float(ratio.mean())

    # Physical and cross-variable correlations
    if "load_power" in df.columns and "Temperature" in df.columns:
        stats["corr_load_temp_pearson"] = safe_corr(df["load_power"], df["Temperature"], "pearson")
        stats["corr_load_temp_spearman"] = safe_corr(df["load_power"], df["Temperature"], "spearman")

    if "wind_power" in df.columns and "Wind Speed" in df.columns:
        stats["corr_wind_speed_spearman"] = safe_corr(df["wind_power"], df["Wind Speed"], "spearman")

    if "solar_power" in df.columns and "GHI" in df.columns:
        stats["corr_solar_ghi_pearson"] = safe_corr(df["solar_power"], df["GHI"], "pearson")

    if "load_power" in df.columns and "solar_power" in df.columns:
        stats["corr_load_solar_pearson"] = safe_corr(df["load_power"], df["solar_power"], "pearson")

    if "load_power" in df.columns and "wind_power" in df.columns:
        stats["corr_load_wind_pearson"] = safe_corr(df["load_power"], df["wind_power"], "pearson")

    return stats


def parse_zone_metadata(file_path: Path) -> dict:
    """Parse ISO operator and zone identifier from dataset filenames such as ERCOT_zone_3_..."""
    stem = file_path.stem
    parts = stem.split("_")
    iso = parts[0] if len(parts) > 0 else "UNKNOWN"
    zone = "UNKNOWN"
    for i, token in enumerate(parts):
        if token.lower() == "zone" and i + 1 < len(parts):
            zone = f"zone_{parts[i + 1]}"
            break
    return {
        "dataset_id": stem,
        "file_name": file_path.name,
        "iso": iso,
        "zone": zone,
    }


def build_features_dataframe(config: dict, tracker: ProgressTracker) -> pd.DataFrame:
    """Load all CSV files with live progress percentage, elapsed time, and ETA."""
    tracker.start_stage(1, "Reading CSV datasets and extracting time-series & weather features")
    folder = Path(config["input_dir"])
    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in directory '{config['input_dir']}'.")

    total_files = len(csv_files)
    log_every = max(1, int(config.get("progress_log_every_n_files", 1)))
    rows = []
    power_cols = ["load_power", "wind_power", "solar_power"]

    loop_start = time.perf_counter()
    iterator = _tqdm(csv_files, desc="Extracting features", unit="file") if HAS_TQDM else csv_files

    for idx, csv_path in enumerate(iterator, start=1):
        file_t0 = time.perf_counter()
        df = pd.read_csv(csv_path, low_memory=False)
        df = detect_and_set_datetime_index(df, time_col=config["time_col"])

        row = parse_zone_metadata(csv_path)
        row["n_rows"] = int(len(df))
        row["missing_ratio_overall"] = float(df.isna().mean().mean())

        for pcol in power_cols:
            if pcol in df.columns:
                row.update(
                    extract_power_series_stats(
                        s=df[pcol],
                        prefix=pcol,
                        zero_eps=config["zero_eps"],
                        adf_max_samples=config["adf_max_samples"],
                        entropy_max_samples=config["entropy_max_samples"],
                        random_seed=config["random_seed"],
                    )
                )

        row.update(extract_weather_and_coupling_stats(df))
        rows.append(row)

        elapsed_loop = time.perf_counter() - loop_start
        avg_per_file = elapsed_loop / idx
        remaining_files = total_files - idx
        eta_sec = avg_per_file * remaining_files
        pct_done = (idx / total_files) * 100.0
        file_sec = time.perf_counter() - file_t0

        if HAS_TQDM:
            iterator.set_postfix_str(f"{csv_path.stem[:24]} | ETA {format_duration(eta_sec)}")

        if (idx % log_every == 0) or (idx == total_files):
            print(
                f"  [{idx:02d}/{total_files:02d}] ({pct_done:5.1f}%) | "
                f"File: {csv_path.name} ({file_sec:.1f}s) | "
                f"Elapsed: {format_duration(elapsed_loop)} | "
                f"Remaining (ETA): {format_duration(eta_sec)} | "
                f"Left: {remaining_files} files",
                flush=True,
            )

    tracker.end_stage(f"Processed {total_files} datasets")
    return pd.DataFrame(rows).set_index("dataset_id")


def select_three_distant_zones(
    feat_df: pd.DataFrame,
    tracker: ProgressTracker,
    n_clusters: int = 4,
    pca_variance_ratio: float = 0.90,
    max_pca_components: int = 10,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Standardize features, run PCA and clustering, and select 3 maximally separated zones."""
    tracker.start_stage(2, "Scaling features, running PCA & clustering, and searching optimal triplet")
    meta_cols = ["file_name", "iso", "zone", "n_rows", "missing_ratio_overall"]
    numeric_cols = [c for c in feat_df.columns if c not in meta_cols]

    valid_numeric_cols = [
        c for c in numeric_cols if feat_df[c].notna().mean() > 0.5 and feat_df[c].nunique(dropna=True) > 1
    ]
    if len(feat_df) < 3:
        raise ValueError("At least 3 datasets are required to select 3 distinct representative zones.")

    prep_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    X_scaled = prep_pipe.fit_transform(feat_df[valid_numeric_cols])

    pca_probe = PCA(random_state=random_seed).fit(X_scaled)
    cum_var = np.cumsum(pca_probe.explained_variance_ratio_)
    n_comp = int(np.searchsorted(cum_var, pca_variance_ratio) + 1)
    n_comp = max(2, min(n_comp, max_pca_components, len(feat_df) - 1, X_scaled.shape[1]))

    pca = PCA(n_components=n_comp, random_state=random_seed)
    X_pca = pca.fit_transform(X_scaled)
    print(f"  PCA retained {n_comp} components ({cum_var[n_comp - 1] * 100:.1f}% variance).", flush=True)

    actual_clusters = min(n_clusters, len(feat_df))
    cluster_model = AgglomerativeClustering(
        n_clusters=actual_clusters, metric="euclidean", linkage="ward"
    )
    clusters = cluster_model.fit_predict(X_pca)

    enriched_df = feat_df.copy()
    enriched_df["cluster_id"] = clusters
    enriched_df["pca_1"] = X_pca[:, 0]
    enriched_df["pca_2"] = X_pca[:, 1] if X_pca.shape[1] > 1 else 0.0

    # Search all 3-zone combinations with progress updates for large candidate sets
    indices = list(range(len(enriched_df)))
    combos = list(combinations(indices, 3))
    total_combos = len(combos)
    best_triplet: tuple[int, int, int] | None = None
    best_score = -1.0

    combo_t0 = time.perf_counter()
    report_step = max(1, total_combos // 5)

    for step_idx, (i, j, k) in enumerate(combos, start=1):
        p1, p2, p3 = X_pca[i], X_pca[j], X_pca[k]
        d12 = float(np.linalg.norm(p1 - p2))
        d13 = float(np.linalg.norm(p1 - p3))
        d23 = float(np.linalg.norm(p2 - p3))
        pairwise_sum = d12 + d13 + d23
        min_pair = min(d12, d13, d23)

        distinct_clusters = len({clusters[i], clusters[j], clusters[k]})
        cluster_bonus = 0.25 * pairwise_sum * distinct_clusters
        score = pairwise_sum + 0.5 * min_pair + cluster_bonus

        if score > best_score:
            best_score = score
            best_triplet = (i, j, k)

        if (step_idx % report_step == 0) or (step_idx == total_combos):
            pct = (step_idx / total_combos) * 100.0
            print(f"  Evaluating zone triplets: {step_idx}/{total_combos} ({pct:.0f}%)", flush=True)

    assert best_triplet is not None
    selected_idx = list(best_triplet)
    selected_df = enriched_df.iloc[selected_idx].copy()

    selected_ids = list(selected_df.index)
    dist_matrix = np.zeros((3, 3), dtype=float)
    for r_idx, i in enumerate(selected_idx):
        for c_idx, j in enumerate(selected_idx):
            dist_matrix[r_idx, c_idx] = float(np.linalg.norm(X_pca[i] - X_pca[j]))

    dist_df = pd.DataFrame(dist_matrix, index=selected_ids, columns=selected_ids)

    avg_dists = []
    for r_idx in range(3):
        other_dists = [dist_matrix[r_idx, c_idx] for c_idx in range(3) if c_idx != r_idx]
        avg_dists.append(float(np.mean(other_dists)))
    selected_df["avg_pca_distance_to_other_two"] = avg_dists

    tracker.end_stage(f"Triplet search finished in {time.perf_counter() - combo_t0:.2f}s")
    return enriched_df, selected_df, dist_df, X_pca


def plot_pca_and_distances(
    clustered_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    output_png: str,
    output_svg: str,
    tracker: ProgressTracker,
) -> None:
    """Plot 2D PCA projection of all zones, cluster memberships, and selected distant zones."""
    tracker.start_stage(3, "Exporting CSV outputs and generating PCA & distance plots")
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(10.5, 7.0), dpi=300)

    unique_clusters = sorted(clustered_df["cluster_id"].unique())
    cmap = plt.get_cmap("tab10")

    for idx, cid in enumerate(unique_clusters):
        sub = clustered_df[clustered_df["cluster_id"] == cid]
        ax.scatter(
            sub["pca_1"],
            sub["pca_2"],
            s=65,
            alpha=0.75,
            color=cmap(idx % 10),
            edgecolors="white",
            linewidths=0.6,
            label=f"Cluster {cid} (n={len(sub)})",
        )

    sel_coords = selected_df[["pca_1", "pca_2"]].to_numpy(dtype=float)
    sel_labels = list(selected_df.index)

    ax.scatter(
        sel_coords[:, 0],
        sel_coords[:, 1],
        s=240,
        facecolors="none",
        edgecolors="crimson",
        linewidths=2.4,
        zorder=5,
        label="Selected 3 Diverse Zones",
    )

    for (i, label_i), (j, label_j) in combinations(enumerate(sel_labels), 2):
        x1, y1 = sel_coords[i]
        x2, y2 = sel_coords[j]
        dist_val = float(dist_df.loc[label_i, label_j])
        ax.plot(
            [x1, x2],
            [y1, y2],
            linestyle="--",
            linewidth=1.5,
            color="crimson",
            alpha=0.8,
            zorder=4,
        )
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        ax.text(
            mx,
            my,
            f"d={dist_val:.2f}",
            fontsize=8.5,
            fontweight="bold",
            color="crimson",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="crimson", alpha=0.85),
            zorder=6,
        )

    for ds_id, row in selected_df.iterrows():
        ax.annotate(
            f"{ds_id}\n(C{int(row['cluster_id'])})",
            xy=(row["pca_1"], row["pca_2"]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF8DC", edgecolor="#444444", alpha=0.92),
            zorder=7,
        )

    ax.set_title("PCA Projection of ISO Zones, Clusters, and Selected Representative Triplet", fontsize=12.5, pad=12)
    ax.set_xlabel("Principal Component 1 (PC1)", fontsize=10.5)
    ax.set_ylabel("Principal Component 2 (PC2)", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_svg)
    plt.close(fig)
    tracker.end_stage("Saved PNG and SVG figures")


def explain_selected_zones(
    full_df: pd.DataFrame, selected_df: pd.DataFrame, dist_df: pd.DataFrame
) -> None:
    """Print summary of selected zones, pairwise PCA distances, and key feature deviations."""
    print("\n" + "=" * 78)
    print("Selected 3 Representative Zones & Pairwise PCA Distance Matrix")
    print("=" * 78)
    print("\nPairwise PCA Distance Matrix:")
    print(dist_df.round(3).to_string())

    global_means = full_df.mean(numeric_only=True)

    for rank, (ds_id, row) in enumerate(selected_df.iterrows(), start=1):
        print(f"\n[{rank}] Dataset: {ds_id} | ISO: {row.get('iso')} | Cluster: {int(row['cluster_id'])}")
        print(f"    Mean PCA distance to other 2 selected zones: {row['avg_pca_distance_to_other_two']:.3f}")

        highlights = []
        for col, label in [
            ("load_power_mean", "Mean Load (pu)"),
            ("load_power_abs_ramp1m_p99", "Load 1m Ramp P99 (pu/min)"),
            ("load_power_perm_entropy_norm", "Load Permutation Entropy"),
            ("corr_load_temp_pearson", "Load-Temp Pearson Corr"),
            ("wind_power_mean", "Mean Wind (pu)"),
            ("wind_power_zero_share", "Wind Near-Zero Share"),
            ("wind_power_abs_ramp1m_p99", "Wind 1m Ramp P99 (pu/min)"),
            ("solar_power_mean", "Mean Solar (pu)"),
            ("solar_power_zero_share", "Solar Near-Zero Share"),
            ("wx_temperature_mean", "Mean Temperature (C)"),
            ("wx_relative_humidity_mean", "Mean Relative Humidity"),
            ("wx_dni_to_ghi_ratio_mean", "DNI/GHI Ratio"),
        ]:
            if col in row and col in global_means and pd.notna(row[col]) and pd.notna(global_means[col]):
                diff = row[col] - global_means[col]
                direction = "above" if diff > 0 else "below"
                highlights.append(f"{label}: {row[col]:.3f} ({direction} global mean {global_means[col]:.3f})")

        for item in highlights[:8]:
            print(f"    - {item}")


def main() -> None:
    """Run full EDA pipeline with live progress tracking, elapsed time, and ETA."""
    tracker = ProgressTracker(total_stages=3)

    full_features_df = build_features_dataframe(CONFIG, tracker=tracker)

    clustered_df, selected_df, dist_df, _ = select_three_distant_zones(
        feat_df=full_features_df,
        tracker=tracker,
        n_clusters=CONFIG["n_clusters"],
        pca_variance_ratio=CONFIG["pca_variance_ratio"],
        max_pca_components=CONFIG["max_pca_components"],
        random_seed=CONFIG["random_seed"],
    )

    plot_pca_and_distances(
        clustered_df=clustered_df,
        selected_df=selected_df,
        dist_df=dist_df,
        output_png=CONFIG["output_pca_plot_png"],
        output_svg=CONFIG["output_pca_plot_svg"],
        tracker=tracker,
    )

    clustered_df.to_csv(CONFIG["output_features_csv"], encoding="utf-8-sig")
    selected_df.to_csv(CONFIG["output_selected_csv"], encoding="utf-8-sig")
    dist_df.to_csv(CONFIG["output_distance_csv"], encoding="utf-8-sig")

    total_time = time.perf_counter() - tracker.pipeline_start
    print(f"\nAll CSV outputs saved. Total pipeline duration: {format_duration(total_time)}", flush=True)

    explain_selected_zones(clustered_df, selected_df, dist_df)


if __name__ == "__main__":
    main()