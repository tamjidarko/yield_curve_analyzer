"""
US Treasury Yield Curve Analyzer
================================
A comprehensive tool for analyzing Treasury yield curves, spreads, term structure,
and breakeven inflation rates using FRED (Federal Reserve Economic Data).

Data Source: FRED (St. Louis Fed) — free, no API key required for CSV endpoint.
Optional: Pass a FRED API key for higher rate limits via fredapi.

Author: Saf
Last Updated: 2026-02-28
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
from datetime import datetime, timedelta
from pathlib import Path
import requests
import hashlib
import json
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Correct FRED series IDs for Treasury constant-maturity yields
NOMINAL_SERIES = {
    "3M":  "DGS3MO",
    "1Y":  "DGS1",
    "2Y":  "DGS2",
    "5Y":  "DGS5",
    "7Y":  "DGS7",
    "10Y": "DGS10",
    "20Y": "DGS20",
    "30Y": "DGS30",
}

TIPS_SERIES = {
    "5Y_TIPS":  "DFII5",
    "10Y_TIPS": "DFII10",
}

BREAKEVEN_SERIES = {
    "5Y_BE":  "T5YIE",
    "10Y_BE": "T10YIE",
    "5Y5Y_FWD_INFL": "T5YIFR",  # 5-Year, 5-Year Forward Inflation Expectation
}

POLICY_SERIES = {
    "FedFunds": "DFF",  # Federal Funds Effective Rate
}

ALL_SERIES = {**NOMINAL_SERIES, **TIPS_SERIES, **BREAKEVEN_SERIES, **POLICY_SERIES}

# Maturity in years — used for curve plotting and forward rate math
MATURITY_YEARS = {
    "3M": 0.25, "1Y": 1, "2Y": 2, "5Y": 5, "7Y": 7,
    "10Y": 10, "20Y": 20, "30Y": 30,
}

# Plotting defaults
PLOT_STYLE = "seaborn-v0_8"
DEFAULT_FIGSIZE = (14, 8)
SPREAD_COLOR = "#1a3a5c"
INVERSION_COLOR = "#c0392b"
FILL_ALPHA = 0.25


# ---------------------------------------------------------------------------
# Data fetching utilities
# ---------------------------------------------------------------------------

def fetch_fred_csv(series_id: str, start: str, end: str) -> pd.Series:
    """
    Fetch a single FRED series via the public CSV endpoint (no API key needed).
    Returns a pd.Series with DatetimeIndex.
    """
    url = (
        f"https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={series_id}&cosd={start}&coed={end}"
    )
    try:
        df = pd.read_csv(url, parse_dates=["DATE"], index_col="DATE", na_values=".")
        series = df.iloc[:, 0].dropna().astype(float)
        series.name = series_id
        return series
    except Exception as e:
        raise ConnectionError(f"Failed to fetch {series_id} from FRED: {e}")


def fetch_fred_api(series_id: str, start: str, end: str, api_key: str) -> pd.Series:
    """
    Fetch a single FRED series via the JSON API (requires free API key).
    """
    url = (
        f"https://api.stlouisfed.org/fred/series/observations"
        f"?series_id={series_id}&observation_start={start}&observation_end={end}"
        f"&api_key={api_key}&file_type=json"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()["observations"]
    records = [
        (pd.Timestamp(obs["date"]), float(obs["value"]))
        for obs in data
        if obs["value"] != "."
    ]
    if not records:
        raise ValueError(f"No data returned for {series_id}")
    dates, values = zip(*records)
    return pd.Series(values, index=pd.DatetimeIndex(dates), name=series_id)


# ---------------------------------------------------------------------------
# Cache layer
# ---------------------------------------------------------------------------

class FREDCache:
    """Simple file-based cache for FRED data to avoid redundant downloads."""

    def __init__(self, cache_dir: str = ".fred_cache", stale_hours: int = 12):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.stale_hours = stale_hours

    def _key(self, series_id: str, start: str, end: str) -> str:
        raw = f"{series_id}|{start}|{end}"
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, series_id: str, start: str, end: str) -> pd.Series | None:
        key = self._key(series_id, start, end)
        path = self.cache_dir / f"{key}.csv"
        meta_path = self.cache_dir / f"{key}.json"

        if not path.exists() or not meta_path.exists():
            return None

        # Check staleness
        with open(meta_path) as f:
            meta = json.load(f)
        cached_at = datetime.fromisoformat(meta["cached_at"])
        if datetime.now() - cached_at > timedelta(hours=self.stale_hours):
            return None

        series = pd.read_csv(path, parse_dates=["DATE"], index_col="DATE").iloc[:, 0]
        series.name = series_id
        return series

    def put(self, series_id: str, start: str, end: str, data: pd.Series):
        key = self._key(series_id, start, end)
        path = self.cache_dir / f"{key}.csv"
        meta_path = self.cache_dir / f"{key}.json"

        df = pd.DataFrame({series_id: data})
        df.index.name = "DATE"
        df.to_csv(path)

        with open(meta_path, "w") as f:
            json.dump({"series_id": series_id, "start": start, "end": end,
                        "cached_at": datetime.now().isoformat()}, f)


# ---------------------------------------------------------------------------
# Core Analyzer
# ---------------------------------------------------------------------------

class YieldCurveAnalyzer:
    """
    Comprehensive US Treasury yield curve analysis toolkit.

    Features
    --------
    - Full nominal curve (3M through 30Y) from FRED
    - TIPS real yields and breakeven inflation
    - Key spreads: 2s10s, 3m10y (NY Fed recession model input), 5s30s
    - Butterfly spread (2s5s10s) for curvature
    - Implied forward rates (e.g., 5Y5Y)
    - Spread momentum / Z-scores
    - Yield curve inversion detection
    - Fed Funds overlay
    """

    def __init__(self, fred_api_key: str | None = None, cache_dir: str = ".fred_cache"):
        self.api_key = fred_api_key
        self.cache = FREDCache(cache_dir=cache_dir)
        self.nominal: pd.DataFrame | None = None    # Nominal yields
        self.tips: pd.DataFrame | None = None        # TIPS real yields
        self.breakevens: pd.DataFrame | None = None  # Breakeven inflation
        self.fed_funds: pd.Series | None = None      # Fed Funds rate
        self.spreads: pd.DataFrame | None = None     # Computed spreads
        self.start_date: str | None = None
        self.end_date: str | None = None

    # ------------------------------------------------------------------
    # Data fetching
    # ------------------------------------------------------------------

    def _fetch_series(self, series_id: str, start: str, end: str) -> pd.Series:
        """Fetch a single series: cache → API (if key) → CSV fallback."""
        # Try cache
        cached = self.cache.get(series_id, start, end)
        if cached is not None:
            return cached

        # Try fredapi if key provided
        if self.api_key:
            try:
                data = fetch_fred_api(series_id, start, end, self.api_key)
                self.cache.put(series_id, start, end, data)
                return data
            except Exception:
                pass  # Fall through to CSV

        # CSV endpoint (no key required)
        data = fetch_fred_csv(series_id, start, end)
        self.cache.put(series_id, start, end, data)
        return data

    def fetch_data(self, start_date: str | None = None, end_date: str | None = None,
                   lookback_years: int = 2) -> None:
        """
        Fetch all yield curve data from FRED.

        Parameters
        ----------
        start_date : str, optional
            Start date in YYYY-MM-DD format. Defaults to `lookback_years` ago.
        end_date : str, optional
            End date in YYYY-MM-DD format. Defaults to today.
        lookback_years : int
            Default lookback if start_date not provided.
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365 * lookback_years)).strftime("%Y-%m-%d")

        self.start_date = start_date
        self.end_date = end_date

        print(f"Fetching FRED data: {start_date} → {end_date}")
        print("-" * 50)

        # --- Nominal yields ---
        nominal_data = {}
        for label, fred_id in NOMINAL_SERIES.items():
            try:
                nominal_data[label] = self._fetch_series(fred_id, start_date, end_date)
                print(f"  ✓ {label:<6} ({fred_id}): {len(nominal_data[label]):>5} obs")
            except Exception as e:
                print(f"  ✗ {label:<6} ({fred_id}): {e}")

        if len(nominal_data) < 3:
            raise RuntimeError(
                f"Only fetched {len(nominal_data)} nominal series. "
                "Check your internet connection or try again later."
            )
        self.nominal = pd.DataFrame(nominal_data).ffill()

        # --- TIPS real yields ---
        tips_data = {}
        for label, fred_id in TIPS_SERIES.items():
            try:
                tips_data[label] = self._fetch_series(fred_id, start_date, end_date)
                print(f"  ✓ {label:<12} ({fred_id}): {len(tips_data[label]):>5} obs")
            except Exception as e:
                print(f"  ✗ {label:<12} ({fred_id}): {e}")
        self.tips = pd.DataFrame(tips_data).ffill() if tips_data else None

        # --- Breakevens ---
        be_data = {}
        for label, fred_id in BREAKEVEN_SERIES.items():
            try:
                be_data[label] = self._fetch_series(fred_id, start_date, end_date)
                print(f"  ✓ {label:<16} ({fred_id}): {len(be_data[label]):>5} obs")
            except Exception as e:
                print(f"  ✗ {label:<16} ({fred_id}): {e}")
        self.breakevens = pd.DataFrame(be_data).ffill() if be_data else None

        # --- Fed Funds ---
        try:
            self.fed_funds = self._fetch_series("DFF", start_date, end_date)
            print(f"  ✓ {'FedFunds':<6} (DFF): {len(self.fed_funds):>5} obs")
        except Exception as e:
            print(f"  ✗ FedFunds (DFF): {e}")

        print("-" * 50)
        print(f"Nominal curve: {list(self.nominal.columns)}")
        print(f"Date range:    {self.nominal.index.min().date()} → {self.nominal.index.max().date()}")
        print(f"Observations:  {len(self.nominal)}")

    # ------------------------------------------------------------------
    # Spread calculations
    # ------------------------------------------------------------------

    def calculate_spreads(self) -> pd.DataFrame:
        """
        Compute key yield curve spreads (in basis points).

        Returns a DataFrame with:
        - 2s10s:    10Y − 2Y   (most-watched slope measure)
        - 3m10y:    10Y − 3M   (NY Fed recession probability input)
        - 5s30s:    30Y − 5Y   (long-end steepness)
        - 2s5s10s:  2×5Y − 2Y − 10Y  (butterfly, measures curvature)
        """
        self._require_nominal()
        df = self.nominal
        spreads = pd.DataFrame(index=df.index)

        # All spreads in basis points (multiply pct-point differences by 100)
        if {"2Y", "10Y"}.issubset(df.columns):
            spreads["2s10s"] = (df["10Y"] - df["2Y"]) * 100

        if {"3M", "10Y"}.issubset(df.columns):
            spreads["3m10y"] = (df["10Y"] - df["3M"]) * 100

        if {"5Y", "30Y"}.issubset(df.columns):
            spreads["5s30s"] = (df["30Y"] - df["5Y"]) * 100

        if {"2Y", "5Y", "10Y"}.issubset(df.columns):
            spreads["2s5s10s"] = (2 * df["5Y"] - df["2Y"] - df["10Y"]) * 100

        self.spreads = spreads
        print(f"✓ Calculated spreads: {list(spreads.columns)}  (all in basis points)")
        return spreads

    # ------------------------------------------------------------------
    # Forward rates
    # ------------------------------------------------------------------

    def calculate_forward_rates(self) -> pd.DataFrame:
        """
        Calculate implied forward rates from the spot curve.

        Uses bootstrapped forward rate formula:
            f(t1, t2) = [(1+r2)^t2 / (1+r1)^t1]^(1/(t2-t1)) − 1

        Returns forward rates in percent (annualized).
        """
        self._require_nominal()
        df = self.nominal
        fwd = pd.DataFrame(index=df.index)

        def _implied_forward(spot_short, t_short, spot_long, t_long):
            """Compute implied forward rate between two maturities."""
            r1 = spot_short / 100
            r2 = spot_long / 100
            dt = t_long - t_short
            if dt <= 0:
                return np.nan
            fwd_rate = ((1 + r2) ** t_long / (1 + r1) ** t_short) ** (1 / dt) - 1
            return fwd_rate * 100

        # 5Y5Y forward: the 5-year rate starting 5 years from now
        if {"5Y", "10Y"}.issubset(df.columns):
            fwd["5Y5Y_fwd"] = df.apply(
                lambda row: _implied_forward(row["5Y"], 5, row["10Y"], 10), axis=1
            )

        # 2Y3Y forward: 3-year rate starting 2 years from now
        if {"2Y", "5Y"}.issubset(df.columns):
            fwd["2Y3Y_fwd"] = df.apply(
                lambda row: _implied_forward(row["2Y"], 2, row["5Y"], 5), axis=1
            )

        # 1Y1Y forward: 1-year rate starting 1 year from now
        if {"1Y", "2Y"}.issubset(df.columns):
            fwd["1Y1Y_fwd"] = df.apply(
                lambda row: _implied_forward(row["1Y"], 1, row["2Y"], 2), axis=1
            )

        self.forwards = fwd
        print(f"✓ Calculated forward rates: {list(fwd.columns)}")
        return fwd

    # ------------------------------------------------------------------
    # Momentum / Z-scores
    # ------------------------------------------------------------------

    def calculate_momentum(self, windows: list[int] | None = None) -> pd.DataFrame:
        """
        Calculate rate-of-change and rolling Z-scores for key spreads.

        Parameters
        ----------
        windows : list of int
            Rolling windows in trading days. Default: [20, 60] (~1mo, ~3mo).
        """
        if self.spreads is None:
            self.calculate_spreads()

        if windows is None:
            windows = [20, 60]

        momentum = pd.DataFrame(index=self.spreads.index)

        for spread_name in self.spreads.columns:
            series = self.spreads[spread_name]

            for w in windows:
                # Rate of change (bps change over window)
                momentum[f"{spread_name}_chg_{w}d"] = series.diff(w)

                # Rolling Z-score: (current − rolling mean) / rolling std
                roll_mean = series.rolling(w).mean()
                roll_std = series.rolling(w).std()
                momentum[f"{spread_name}_zscore_{w}d"] = (series - roll_mean) / roll_std

        self.momentum = momentum
        print(f"✓ Calculated momentum metrics ({len(momentum.columns)} columns)")
        return momentum

    # ------------------------------------------------------------------
    # Inversion analysis
    # ------------------------------------------------------------------

    def analyze_inversions(self, spread_name: str = "2s10s") -> dict:
        """
        Detect and report yield curve inversion periods.

        Parameters
        ----------
        spread_name : str
            Which spread to analyze. Default '2s10s'.

        Returns
        -------
        dict with inversion statistics.
        """
        if self.spreads is None or spread_name not in self.spreads.columns:
            self.calculate_spreads()
            if spread_name not in self.spreads.columns:
                raise ValueError(f"Spread '{spread_name}' not available.")

        series = self.spreads[spread_name].dropna()
        is_inverted = series < 0

        # Detect contiguous inversion periods
        periods = []
        in_inv = False
        start = None

        for date, inv in is_inverted.items():
            if inv and not in_inv:
                in_inv = True
                start = date
            elif not inv and in_inv:
                in_inv = False
                periods.append({"start": start, "end": date,
                                "days": (date - start).days,
                                "min_spread": series.loc[start:date].min()})
        if in_inv:
            periods.append({"start": start, "end": series.index[-1],
                            "days": (series.index[-1] - start).days,
                            "min_spread": series.loc[start:].min(),
                            "ongoing": True})

        current = series.iloc[-1]
        result = {
            "spread": spread_name,
            "current_bps": round(current, 1),
            "is_inverted": current < 0,
            "inversion_periods": periods,
            "pct_days_inverted": round(is_inverted.mean() * 100, 1),
            "deepest_inversion_bps": round(series.min(), 1),
        }

        # Print summary
        print(f"\n{'=' * 55}")
        print(f"  INVERSION ANALYSIS: {spread_name}")
        print(f"{'=' * 55}")
        print(f"  Current spread:        {current:>8.1f} bp")
        print(f"  Status:                {'⚠️  INVERTED' if current < 0 else '✅ Normal'}")
        print(f"  Days inverted:         {result['pct_days_inverted']:>7.1f}% of period")
        print(f"  Deepest inversion:     {result['deepest_inversion_bps']:>8.1f} bp")

        if periods:
            print(f"  Inversion periods:     {len(periods)}")
            for i, p in enumerate(periods):
                ongoing = p.get("ongoing", False)
                end_str = "ongoing" if ongoing else p["end"].strftime("%Y-%m-%d")
                print(f"    {i+1}. {p['start'].strftime('%Y-%m-%d')} → {end_str}  "
                      f"({p['days']}d, min={p['min_spread']:.1f} bp)")
        else:
            print(f"  No inversions detected in this period.")
        print(f"{'=' * 55}\n")

        return result

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plot_current_curve(self, compare_date: str | None = None):
        """
        Plot the current yield curve snapshot, optionally compared to a past date.
        """
        self._require_nominal()
        fig, ax = plt.subplots(figsize=(12, 6))

        tenors = [k for k in MATURITY_YEARS if k in self.nominal.columns]
        x = [MATURITY_YEARS[t] for t in tenors]

        # Current curve
        latest = self.nominal.iloc[-1]
        y_now = [latest[t] for t in tenors]
        ax.plot(x, y_now, "o-", color="#1a3a5c", linewidth=2.5, markersize=8,
                label=f"Current ({self.nominal.index[-1].strftime('%Y-%m-%d')})", zorder=3)

        # Comparison curve
        if compare_date:
            try:
                comp_idx = self.nominal.index.asof(pd.Timestamp(compare_date))
                comp_row = self.nominal.loc[comp_idx]
                y_comp = [comp_row[t] for t in tenors]
                ax.plot(x, y_comp, "s--", color="#c0392b", linewidth=2, markersize=7,
                        label=f"Comparison ({comp_idx.strftime('%Y-%m-%d')})", alpha=0.8)
            except Exception:
                print(f"⚠️  Could not find data for {compare_date}")

        # Fed Funds overlay
        if self.fed_funds is not None and len(self.fed_funds) > 0:
            ff = self.fed_funds.iloc[-1]
            ax.axhline(ff, color="#e67e22", linestyle=":", linewidth=1.5,
                       label=f"Fed Funds ({ff:.2f}%)", alpha=0.8)

        ax.set_xlabel("Maturity (Years)", fontsize=12)
        ax.set_ylabel("Yield (%)", fontsize=12)
        ax.set_title("US Treasury Yield Curve", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(tenors)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig

    def plot_yield_evolution(self, tenors: list[str] | None = None):
        """Plot yield time series for selected tenors with Fed Funds overlay."""
        self._require_nominal()
        if tenors is None:
            tenors = ["2Y", "5Y", "10Y", "30Y"]
        tenors = [t for t in tenors if t in self.nominal.columns]

        fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
        colors = ["#2c3e50", "#2980b9", "#27ae60", "#8e44ad"]

        for i, tenor in enumerate(tenors):
            ax.plot(self.nominal.index, self.nominal[tenor],
                    linewidth=1.8, color=colors[i % len(colors)], label=tenor)

        if self.fed_funds is not None:
            ax.plot(self.fed_funds.index, self.fed_funds,
                    linewidth=1.5, color="#e67e22", linestyle=":", label="Fed Funds", alpha=0.8)

        ax.set_xlabel("Date", fontsize=12)
        ax.set_ylabel("Yield (%)", fontsize=12)
        ax.set_title("Treasury Yields Over Time", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        fig.tight_layout()
        return fig

    def plot_spreads(self, include: list[str] | None = None):
        """Plot spread time series with inversion shading."""
        if self.spreads is None:
            self.calculate_spreads()

        if include is None:
            include = [c for c in ["2s10s", "3m10y"] if c in self.spreads.columns]

        n = len(include)
        fig, axes = plt.subplots(n, 1, figsize=(14, 5 * n), sharex=True)
        if n == 1:
            axes = [axes]

        for ax, name in zip(axes, include):
            series = self.spreads[name].dropna()
            ax.plot(series.index, series, linewidth=1.8, color=SPREAD_COLOR, label=name)
            ax.axhline(0, color=INVERSION_COLOR, linestyle="--", linewidth=1, alpha=0.7)
            ax.fill_between(series.index, series, 0,
                            where=(series < 0), alpha=FILL_ALPHA, color=INVERSION_COLOR,
                            label="Inverted")
            ax.set_ylabel("Spread (bps)", fontsize=11)
            ax.set_title(f"{name} Spread", fontsize=13, fontweight="bold")
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)

        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45)
        fig.tight_layout()
        return fig

    def plot_breakevens(self):
        """Plot breakeven inflation rates and 5Y5Y forward inflation."""
        if self.breakevens is None or self.breakevens.empty:
            print("⚠️  No breakeven data available.")
            return None

        fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
        palette = {"5Y_BE": "#e74c3c", "10Y_BE": "#2980b9", "5Y5Y_FWD_INFL": "#27ae60"}
        labels = {"5Y_BE": "5Y Breakeven", "10Y_BE": "10Y Breakeven",
                  "5Y5Y_FWD_INFL": "5Y5Y Fwd Inflation"}

        for col in self.breakevens.columns:
            if col in palette:
                ax.plot(self.breakevens.index, self.breakevens[col],
                        linewidth=1.8, color=palette[col], label=labels.get(col, col))

        # 2% target line
        ax.axhline(2.0, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="2% Target")

        ax.set_xlabel("Date", fontsize=12)
        ax.set_ylabel("Rate (%)", fontsize=12)
        ax.set_title("Breakeven Inflation & Forward Expectations", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        fig.tight_layout()
        return fig

    def plot_real_vs_nominal(self):
        """Plot 10Y nominal yield decomposed into real yield + breakeven."""
        self._require_nominal()
        if self.tips is None or "10Y_TIPS" not in self.tips.columns:
            print("⚠️  No 10Y TIPS data for decomposition.")
            return None

        # Align on common dates
        common = self.nominal[["10Y"]].join(self.tips[["10Y_TIPS"]], how="inner").dropna()

        fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
        ax.fill_between(common.index, 0, common["10Y_TIPS"],
                        alpha=0.4, color="#2980b9", label="10Y Real Yield (TIPS)")
        ax.fill_between(common.index, common["10Y_TIPS"], common["10Y"],
                        alpha=0.4, color="#e74c3c", label="10Y Breakeven (implied)")
        ax.plot(common.index, common["10Y"], linewidth=1.8, color="#2c3e50",
                label="10Y Nominal")

        ax.set_xlabel("Date", fontsize=12)
        ax.set_ylabel("Yield (%)", fontsize=12)
        ax.set_title("10Y Nominal Yield Decomposition: Real Yield + Inflation Expectations",
                      fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        fig.tight_layout()
        return fig

    def plot_momentum_dashboard(self, spread_name: str = "2s10s"):
        """Plot spread level alongside Z-scores for a given spread."""
        if not hasattr(self, "momentum") or self.momentum is None:
            self.calculate_momentum()

        if self.spreads is None or spread_name not in self.spreads.columns:
            print(f"⚠️  Spread '{spread_name}' not available.")
            return None

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                                        gridspec_kw={"height_ratios": [2, 1]})

        # Top: Spread level
        series = self.spreads[spread_name].dropna()
        ax1.plot(series.index, series, linewidth=1.8, color=SPREAD_COLOR)
        ax1.axhline(0, color=INVERSION_COLOR, linestyle="--", linewidth=1, alpha=0.7)
        ax1.fill_between(series.index, series, 0,
                         where=(series < 0), alpha=FILL_ALPHA, color=INVERSION_COLOR)
        ax1.set_ylabel("Spread (bps)", fontsize=11)
        ax1.set_title(f"{spread_name} Spread & Momentum", fontsize=14, fontweight="bold")
        ax1.grid(True, alpha=0.3)

        # Bottom: Z-scores
        for w, color in [(20, "#3498db"), (60, "#e67e22")]:
            col = f"{spread_name}_zscore_{w}d"
            if col in self.momentum.columns:
                ax2.plot(self.momentum.index, self.momentum[col],
                         linewidth=1.5, color=color, label=f"{w}d Z-score")

        ax2.axhline(0, color="gray", linestyle="-", linewidth=0.8, alpha=0.5)
        ax2.axhline(2, color="red", linestyle=":", linewidth=0.8, alpha=0.5)
        ax2.axhline(-2, color="red", linestyle=":", linewidth=0.8, alpha=0.5)
        ax2.set_ylabel("Z-Score", fontsize=11)
        ax2.set_xlabel("Date", fontsize=12)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Summary report
    # ------------------------------------------------------------------

    def generate_report(self) -> str:
        """Generate a text summary of current yield curve conditions."""
        self._require_nominal()
        if self.spreads is None:
            self.calculate_spreads()

        lines = []
        lines.append("=" * 60)
        lines.append("  YIELD CURVE ANALYSIS REPORT")
        lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        lines.append(f"  Period:    {self.start_date} → {self.end_date}")
        lines.append("=" * 60)

        # Current yields
        lines.append("\n  CURRENT NOMINAL YIELDS")
        lines.append("  " + "-" * 40)
        latest = self.nominal.iloc[-1]
        for tenor in MATURITY_YEARS:
            if tenor in self.nominal.columns:
                lines.append(f"    {tenor:<6} {latest[tenor]:>6.2f}%")

        # Fed Funds
        if self.fed_funds is not None and len(self.fed_funds) > 0:
            lines.append(f"    {'FF':<6} {self.fed_funds.iloc[-1]:>6.2f}%")

        # Spreads
        lines.append("\n  KEY SPREADS (basis points)")
        lines.append("  " + "-" * 40)
        latest_sp = self.spreads.iloc[-1]
        for col in self.spreads.columns:
            val = latest_sp[col]
            avg = self.spreads[col].mean()
            std = self.spreads[col].std()
            zscore = (val - avg) / std if std > 0 else 0
            lines.append(f"    {col:<10} {val:>8.1f}   (avg={avg:.1f}, z={zscore:+.1f})")

        # Breakevens
        if self.breakevens is not None and not self.breakevens.empty:
            lines.append("\n  BREAKEVEN INFLATION")
            lines.append("  " + "-" * 40)
            latest_be = self.breakevens.iloc[-1]
            for col in self.breakevens.columns:
                if not pd.isna(latest_be[col]):
                    lines.append(f"    {col:<18} {latest_be[col]:>6.2f}%")

        # Real yields
        if self.tips is not None and not self.tips.empty:
            lines.append("\n  REAL YIELDS (TIPS)")
            lines.append("  " + "-" * 40)
            latest_tips = self.tips.iloc[-1]
            for col in self.tips.columns:
                if not pd.isna(latest_tips[col]):
                    lines.append(f"    {col:<12} {latest_tips[col]:>6.2f}%")

        # Forward rates
        if hasattr(self, "forwards") and self.forwards is not None:
            lines.append("\n  IMPLIED FORWARD RATES")
            lines.append("  " + "-" * 40)
            latest_fwd = self.forwards.iloc[-1]
            for col in self.forwards.columns:
                if not pd.isna(latest_fwd[col]):
                    lines.append(f"    {col:<12} {latest_fwd[col]:>6.2f}%")

        # Curve shape assessment
        lines.append("\n  CURVE SHAPE ASSESSMENT")
        lines.append("  " + "-" * 40)
        if "2s10s" in self.spreads.columns:
            sp = latest_sp["2s10s"]
            if sp < -50:
                shape = "Deeply inverted — strong recession signal"
            elif sp < 0:
                shape = "Inverted — recession warning"
            elif sp < 50:
                shape = "Flat — late-cycle or transition"
            elif sp < 150:
                shape = "Moderately steep — normal"
            else:
                shape = "Steep — early recovery / accommodative"
            lines.append(f"    2s10s: {shape}")

        if "2s5s10s" in self.spreads.columns:
            bf = latest_sp["2s5s10s"]
            if bf > 20:
                curv = "Humped (belly rich) — market expects policy pivot"
            elif bf < -20:
                curv = "Scooped (belly cheap) — unusual stress"
            else:
                curv = "Neutral curvature"
            lines.append(f"    Butterfly: {curv}")

        lines.append("\n" + "=" * 60)

        report = "\n".join(lines)
        print(report)
        return report

    # ------------------------------------------------------------------
    # Save all charts
    # ------------------------------------------------------------------

    def save_all_charts(self, output_dir: str = ".") -> list[str]:
        """Generate and save all charts to disk. Returns list of file paths."""
        output = Path(output_dir)
        output.mkdir(exist_ok=True, parents=True)
        saved = []

        chart_methods = [
            ("yield_curve_snapshot.png", self.plot_current_curve),
            ("yield_evolution.png", self.plot_yield_evolution),
            ("spreads.png", self.plot_spreads),
            ("breakevens.png", self.plot_breakevens),
            ("real_vs_nominal.png", self.plot_real_vs_nominal),
            ("momentum_dashboard.png", self.plot_momentum_dashboard),
        ]

        for filename, method in chart_methods:
            try:
                fig = method()
                if fig is not None:
                    path = output / filename
                    fig.savefig(path, dpi=150, bbox_inches="tight")
                    plt.close(fig)
                    saved.append(str(path))
                    print(f"  ✓ Saved {filename}")
            except Exception as e:
                print(f"  ✗ Error saving {filename}: {e}")

        return saved

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_nominal(self):
        if self.nominal is None or self.nominal.empty:
            raise RuntimeError("No nominal yield data. Call fetch_data() first.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  🏦 US Treasury Yield Curve Analyzer")
    print("  Data Source: FRED (Federal Reserve Economic Data)")
    print("=" * 60)

    analyzer = YieldCurveAnalyzer()

    # Fetch data (2-year lookback by default)
    print("\n📡 Fetching data from FRED...")
    analyzer.fetch_data(lookback_years=2)

    # Analytics
    print("\n🔢 Computing analytics...")
    analyzer.calculate_spreads()
    analyzer.calculate_forward_rates()
    analyzer.calculate_momentum()

    # Inversion analysis
    print("\n🔍 Inversion analysis...")
    analyzer.analyze_inversions("2s10s")
    if "3m10y" in analyzer.spreads.columns:
        analyzer.analyze_inversions("3m10y")

    # Report
    print("\n📋 Summary report...")
    analyzer.generate_report()

    # Charts
    print("\n📊 Generating charts...")
    saved = analyzer.save_all_charts(output_dir="./charts")
    print(f"\n✅ Analysis complete. {len(saved)} charts saved to ./charts/")


if __name__ == "__main__":
    main()
