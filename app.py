from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# Bangkok Airbnb Price Analytics
# IS388 Data Analysis Final Project - Group 7
# ============================================================
ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "airbnb_model.pkl"
DASHBOARD_DATA_PATH = ROOT / "dashboard_data.csv"

st.set_page_config(
    page_title="Bangkok Airbnb | Price Analytics",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------
# Visual styling
# ------------------------------------------------------------
st.markdown(
    """
    <style>
      :root {
        --navy: #0F1B3D;
        --white: #FFFFFF;
        --pink: #FF3D8B;
        --navy-soft: #17264D;
        --navy-card: #142246;
      }
      .stApp {
        background: var(--navy);
        color: var(--white);
      }
      [data-testid="stHeader"] {
        background: rgba(15, 27, 61, .94);
      }
      [data-testid="stSidebar"] {
        background: #0B1531;
        border-right: 1px solid rgba(255,255,255,.12);
      }
      [data-testid="stSidebar"] * { color: var(--white); }
      .block-container {
        max-width: 1480px;
        padding-top: 2.0rem;
        padding-bottom: 3rem;
      }
      .hero-kicker {
        display: inline-block;
        color: var(--pink);
        background: rgba(255,61,139,.10);
        border-left: 3px solid var(--pink);
        border-radius: 4px;
        padding: 5px 9px;
        font-size: .80rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: .55rem;
      }
      .hero-subtitle {
        max-width: 920px;
        color: rgba(255,255,255,.76);
        font-size: 1rem;
        line-height: 1.55;
        margin-bottom: 1.2rem;
      }
      .section-caption {
        color: rgba(255,255,255,.68);
        font-size: .86rem;
        line-height: 1.5;
      }
      .kpi-card {
        background: var(--navy-soft);
        border: 1px solid rgba(255,255,255,.16);
        border-top: 3px solid var(--pink);
        border-radius: 12px;
        padding: 17px 18px 18px 18px;
        min-height: 112px;
        height: 100%;
      }
      .kpi-label {
        color: rgba(255,255,255,.78);
        font-size: .80rem;
        font-weight: 600;
        margin-bottom: 11px;
      }
      .kpi-value {
        color: var(--white);
        font-size: clamp(1.25rem, 1.8vw, 1.8rem);
        font-weight: 650;
        letter-spacing: -.035em;
        line-height: 1.15;
        white-space: normal;
        overflow-wrap: anywhere;
        font-variant-numeric: tabular-nums;
      }
      .kpi-help {
        color: rgba(255,255,255,.58);
        font-size: .73rem;
        margin-top: 7px;
      }
      .result-card {
        background: linear-gradient(115deg, rgba(255,61,139,.20), rgba(255,61,139,.07));
        border: 1px solid rgba(255,61,139,.58);
        border-left: 4px solid var(--pink);
        border-radius: 12px;
        padding: 20px 22px;
      }
      .result-label {
        color: rgba(255,255,255,.78);
        font-size: .82rem;
        font-weight: 600;
      }
      .result-value {
        color: var(--pink);
        font-size: clamp(1.8rem, 3vw, 2.5rem);
        font-weight: 750;
        letter-spacing: -.04em;
        line-height: 1.2;
        margin-top: 5px;
      }
      .result-sub {
        color: rgba(255,255,255,.72);
        font-size: .82rem;
        margin-top: 8px;
      }
      div[data-testid="stForm"] {
        background: rgba(23,38,77,.58);
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 12px;
        padding: 1.15rem 1.2rem 1.25rem 1.2rem;
      }
      div[data-testid="stDataFrame"] { border-radius: 10px; }
      .small-tag {
        color: rgba(255,255,255,.68);
        font-size: .78rem;
      }
      .stButton > button, .stFormSubmitButton > button,
      button[kind="primary"] {
        background: var(--pink) !important;
        border: 1px solid var(--pink) !important;
        color: var(--white) !important;
        font-weight: 700 !important;
      }
      .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: #E92B78 !important;
        border-color: #E92B78 !important;
      }
      [data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: var(--white); }
      [data-testid="stProgressBar"] > div > div { background: var(--pink); }
      a, [data-testid="stSidebar"] a { color: var(--pink) !important; }
      @media (max-width: 900px) {
        .block-container { padding-top: 1.2rem; }
        .kpi-card { min-height: 96px; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Data and model loading
# ------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the optimized prediction model...")
def load_model_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("airbnb_model.pkl was not found beside app.py")
    loaded = joblib.load(MODEL_PATH)
    required = {"pipeline", "feature_columns", "categorical_options", "model_name"}
    missing = required.difference(loaded.keys())
    if missing:
        raise KeyError(f"Model bundle is missing required fields: {sorted(missing)}")
    return loaded


@st.cache_data(show_spinner="Loading Bangkok listing statistics...")
def load_dashboard_data():
    if not DASHBOARD_DATA_PATH.exists():
        return None
    data = pd.read_csv(DASHBOARD_DATA_PATH)
    required_columns = {
        "price_thb", "neighbourhood_cleansed", "latitude", "longitude",
        "property_type", "room_type", "accommodates", "bedrooms",
        "availability_365", "number_of_reviews", "review_scores_rating",
        "host_is_superhost",
    }
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"dashboard_data.csv is missing columns: {sorted(missing)}")

    data["price_thb"] = pd.to_numeric(data["price_thb"], errors="coerce")
    data = data.loc[data["price_thb"].gt(0)].copy()
    for column in ["latitude", "longitude", "accommodates", "bedrooms", "availability_365", "number_of_reviews", "review_scores_rating"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


try:
    bundle = load_model_bundle()
except Exception as exc:
    st.error(f"The prediction model could not be loaded: {exc}")
    st.stop()

try:
    dashboard_df = load_dashboard_data()
except Exception as exc:
    dashboard_df = None
    st.warning(f"Dashboard statistics could not be loaded: {exc}")

pipeline = bundle["pipeline"]
feature_columns = bundle["feature_columns"]
categorical_options = bundle["categorical_options"]
model_name = bundle["model_name"]
dataset_snapshot = bundle.get("dataset_snapshot", "Bangkok listing snapshot")


# ------------------------------------------------------------
# Reported evaluation results from the final notebook run
# These are stored as reference results, not recalculated here.
# ------------------------------------------------------------
BASELINE_METRICS = {
    "Test MAE (THB)": 1404.1224,
    "Test RMSE (THB)": 20581.0369,
    "Test R²": 0.0171,
    "CV MAE (THB)": 1271.7260,
}

OPTIMIZED_METRICS = {
    "Test MAE (THB)": float(bundle.get("holdout_test_mae_thb", 1343.9472)),
    "Test RMSE (THB)": float(bundle.get("holdout_test_rmse_thb", 20551.7997)),
    "Test R²": float(bundle.get("holdout_test_r2", 0.0199)),
    "CV MAE (THB)": float(bundle.get("cv_mae_thb", 1220.7819)),
}

# Recorded permutation-importance results for the optimized Random Forest.
# MAE increase (THB) and standard deviations are copied from the final notebook run.
PERMUTATION_IMPORTANCE = [
    ("accommodates", 307.126, 4.637),
    ("bedrooms", 271.379, 16.388),
    ("latitude", 197.089, 4.391),
    ("minimum_nights", 184.062, 9.308),
    ("longitude", 175.063, 5.682),
    ("bathroom_count", 100.860, 5.890),
    ("availability_365", 70.921, 2.276),
    ("neighbourhood_cleansed", 66.523, 2.440),
    ("property_type", 52.260, 3.868),
    ("number_of_reviews", 52.027, 1.319),
    ("room_type", 50.396, 0.576),
    ("review_scores_rating", 28.180, 5.953),
    ("host_is_superhost", 16.264, 0.792),
    ("beds", 14.397, 3.015),
]


# ------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------
def money(value, decimals=0):
    if pd.isna(value):
        return "—"
    return f"THB {value:,.{decimals}f}"


def render_kpi(label, value, help_text=None):
    help_html = f'<div class="kpi-help">{help_text}</div>' if help_text else ""
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>{help_html}</div>',
        unsafe_allow_html=True,
    )


def get_neighbourhood_centroid(name):
    fallback_lat, fallback_lon = 13.75, 100.50
    if dashboard_df is None:
        return fallback_lat, fallback_lon
    subset = dashboard_df.loc[
        dashboard_df["neighbourhood_cleansed"].astype(str).eq(str(name)),
        ["latitude", "longitude"],
    ].dropna()
    if subset.empty:
        return fallback_lat, fallback_lon
    return float(subset["latitude"].median()), float(subset["longitude"].median())


def most_common_option(series, options, fallback_index=0):
    valid_options = list(options or [])
    if not valid_options:
        return 0
    if series is not None:
        counts = series.dropna().astype(str).value_counts()
        for candidate in counts.index:
            if candidate in valid_options:
                return valid_options.index(candidate)
    return min(fallback_index, len(valid_options) - 1)


def compact_price_band(value):
    if value >= 10000:
        return f"{value / 1000:.0f}k"
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return f"{value:.0f}"


def make_price_distribution(data, bins=12):
    """Create compact labels for the central 99% price histogram."""
    upper = float(data["price_thb"].quantile(0.99))
    central = data.loc[data["price_thb"].le(upper), "price_thb"]
    edges = np.linspace(float(central.min()), upper, bins + 1)
    cut = pd.cut(central, bins=edges, include_lowest=True)
    counts = cut.value_counts(sort=False)
    labels = []
    for interval in counts.index:
        left = compact_price_band(interval.left)
        right = compact_price_band(interval.right)
        labels.append(f"{left}–{right}")
    return pd.DataFrame({"Price band (THB)": labels, "Listings": counts.values})


def pretty_feature_name(name):
    clean = str(name).replace("num__", "").replace("cat__", "")
    replacements = {
        "accommodates": "Guests accommodated",
        "bedrooms": "Bedrooms",
        "beds": "Beds",
        "bathroom_count": "Bathrooms",
        "minimum_nights": "Minimum nights",
        "number_of_reviews": "Number of reviews",
        "review_scores_rating": "Guest rating",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "availability_365": "Availability (365 days)",
        "room_type": "Room type",
        "property_type": "Property type",
        "neighbourhood_cleansed": "Neighbourhood",
        "host_is_superhost": "Superhost status",
    }
    for raw, label in replacements.items():
        if clean == raw:
            return label
        prefix = raw + "_"
        if clean.startswith(prefix):
            category = clean[len(prefix):].replace("_", " ")
            return f"{label}: {category}"
    return clean.replace("_", " ").replace("  ", " ").title()


def render_page_header(kicker, title, subtitle):
    st.markdown(f'<div class="hero-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="hero-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def vega_chart_config():
    """Shared chart styling for the Navy / White / Hot Pink visual system."""
    return {
        "background": "#0F1B3D",
        "view": {"stroke": None},
        "axis": {
            "labelColor": "#FFFFFF",
            "titleColor": "#FFFFFF",
            "gridColor": "#304169",
            "domainColor": "#53658D",
            "tickColor": "#53658D",
            "labelFontSize": 11,
            "titleFontSize": 12,
        },
    }


# ------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------
st.sidebar.markdown("## BANGKOK AIRBNB")
st.sidebar.caption("PRICE ANALYTICS PLATFORM")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Price Prediction", "Model Insights"],
    index=0,
)
st.sidebar.divider()
st.sidebar.caption(f"Model · {model_name}")
st.sidebar.caption(f"Dataset · {dataset_snapshot}")
st.sidebar.caption("IS388 · Data Analysis Final Project · Group 7")


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================
if page == "Overview":
    render_page_header(
        "BANGKOK · THAILAND",
        "Airbnb Market Overview",
        "Explore nightly listing prices, room types, and neighbourhood patterns in the Bangkok dataset used for this project.",
    )

    if dashboard_df is None or dashboard_df.empty:
        st.warning("Overview data is unavailable. Add dashboard_data.csv beside app.py. The Price Prediction page can still be used.")
    else:
        data = dashboard_df.copy()

        st.subheader("Explore the market")
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            room_filter_options = ["All room types"] + sorted(data["room_type"].dropna().astype(str).unique().tolist())
            selected_room_filter = st.selectbox("Room type", room_filter_options, key="overview_room_filter")
        with filter_col2:
            neighbourhood_filter_options = ["All neighbourhoods"] + sorted(data["neighbourhood_cleansed"].dropna().astype(str).unique().tolist())
            selected_neighbourhood_filter = st.selectbox("Neighbourhood", neighbourhood_filter_options, key="overview_neighbourhood_filter")

        if selected_room_filter != "All room types":
            data = data.loc[data["room_type"].astype(str).eq(selected_room_filter)]
        if selected_neighbourhood_filter != "All neighbourhoods":
            data = data.loc[data["neighbourhood_cleansed"].astype(str).eq(selected_neighbourhood_filter)]

        if data.empty:
            st.info("No listings match the selected filters.")
        else:
            total = len(data)
            median_price = float(data["price_thb"].median())
            mean_price = float(data["price_thb"].mean())
            neighbourhood_count = int(data["neighbourhood_cleansed"].nunique())

            kpi_cols = st.columns(4)
            with kpi_cols[0]:
                render_kpi("Valid listings", f"{total:,}")
            with kpi_cols[1]:
                render_kpi("Median nightly price", money(median_price), "Per night · THB")
            with kpi_cols[2]:
                render_kpi("Average nightly price", money(mean_price), "Per night · THB")
            with kpi_cols[3]:
                render_kpi("Neighbourhoods", f"{neighbourhood_count:,}")

            st.caption(
                "KPIs use all valid positive nightly prices in the filtered selection. "
                "The histogram is limited to the central 99% of that selection to make the main distribution easier to read."
            )

            left, right = st.columns([1.35, 1])
            with left:
                st.subheader("Nightly price distribution")
                distribution = make_price_distribution(data)
                distribution_spec = {
                    "mark": {"type": "bar", "color": "#FF3D8B", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
                    "encoding": {
                        "x": {
                            "field": "Price band (THB)", "type": "ordinal", "sort": None,
                            "axis": {"title": "Price band (THB)", "labelAngle": -35, "labelLimit": 75, "labelColor": "#FFFFFF", "titleColor": "#FFFFFF", "labelFontSize": 10, "grid": False},
                        },
                        "y": {
                            "field": "Listings", "type": "quantitative",
                            "axis": {"title": "Listings", "format": ",.0f", "labelColor": "#FFFFFF", "titleColor": "#FFFFFF", "gridColor": "#304169"},
                            "scale": {"zero": True},
                        },
                        "tooltip": [
                            {"field": "Price band (THB)", "type": "ordinal", "title": "Price band"},
                            {"field": "Listings", "type": "quantitative", "format": ",.0f"},
                        ],
                    },
                    "config": vega_chart_config(),
                }
                st.vega_lite_chart(
                    distribution, distribution_spec, width="stretch", height=320, theme=None,
                    alt="Distribution of valid Bangkok Airbnb nightly listing prices, limited to the central 99 percent",
                )
                st.caption("Price bands are shown in compact THB notation; extreme upper-tail listings remain included in KPI statistics.")
            with right:
                st.subheader("Listings by room type")
                room_counts = (
                    data["room_type"].fillna("Unknown").value_counts()
                    .rename_axis("Room type").reset_index(name="Listings")
                )
                room_counts = room_counts.sort_values("Listings", ascending=False)
                room_chart_spec = {
                    "mark": {"type": "bar", "color": "#FF3D8B", "cornerRadiusEnd": 4},
                    "encoding": {
                        "y": {
                            "field": "Room type", "type": "nominal",
                            "sort": {"field": "Listings", "order": "descending"},
                            "axis": {"title": None, "labelColor": "#FFFFFF", "labelFontSize": 11, "labelLimit": 150, "domain": False, "ticks": False},
                        },
                        "x": {
                            "field": "Listings", "type": "quantitative",
                            "axis": {"title": "Listings", "format": ",.0f", "labelColor": "#FFFFFF", "titleColor": "#FFFFFF", "gridColor": "#304169"},
                            "scale": {"zero": True},
                        },
                        "tooltip": [
                            {"field": "Room type", "type": "nominal"},
                            {"field": "Listings", "type": "quantitative", "format": ",.0f"},
                        ],
                    },
                    "config": vega_chart_config(),
                }
                st.vega_lite_chart(
                    room_counts, room_chart_spec, width="stretch", height=320, theme=None,
                    alt="Number of Bangkok Airbnb listings by room type",
                )

            left, right = st.columns([1.05, 1])
            with left:
                st.subheader("Neighbourhood snapshot")
                neighbourhood_stats = (
                    data.groupby("neighbourhood_cleansed", dropna=False)
                    .agg(
                        Listings=("price_thb", "size"),
                        Median_price_THB=("price_thb", "median"),
                    )
                    .sort_values("Listings", ascending=False)
                    .head(12)
                    .reset_index()
                    .rename(columns={
                        "neighbourhood_cleansed": "Neighbourhood",
                        "Median_price_THB": "Median price (THB)",
                    })
                )
                st.dataframe(
                    neighbourhood_stats.style.format({"Median price (THB)": "{:,.0f}"}),
                    width="stretch",
                    height=390,
                    hide_index=True,
                )
            with right:
                st.subheader("Listing locations")
                map_data = data[["latitude", "longitude"]].dropna()
                if len(map_data) > 1800:
                    map_data = map_data.sample(1800, random_state=42)
                if not map_data.empty:
                    st.map(map_data, latitude="latitude", longitude="longitude", width="stretch")
                    st.caption(f"{len(map_data):,} listing coordinates shown. Points are sampled when the filtered selection is larger.")
                else:
                    st.info("No valid coordinates are available for the current selection.")

            st.caption("Source: the project's Bangkok Inside Airbnb listings snapshot. Descriptive patterns do not establish causal relationships.")


# ============================================================
# PAGE 2 — PRICE PREDICTION
# ============================================================
elif page == "Price Prediction":
    render_page_header(
        "MACHINE LEARNING · REGRESSION",
        "Estimate a Nightly Listing Price",
        "Enter a property profile to estimate its nightly asking price in Bangkok. The application uses the optimized Random Forest pipeline selected during model evaluation.",
    )

    room_options = list(categorical_options.get("room_type") or ["Entire home/apt", "Private room", "Shared room"])
    property_options = list(categorical_options.get("property_type") or ["Entire rental unit"])
    neighbourhood_options = list(categorical_options.get("neighbourhood_cleansed") or [])
    if not neighbourhood_options and dashboard_df is not None:
        neighbourhood_options = sorted(dashboard_df["neighbourhood_cleansed"].dropna().astype(str).unique().tolist())
    if not neighbourhood_options:
        neighbourhood_options = ["Unknown"]

    # Choose common, representative defaults rather than alphabetically first categories.
    default_room_index = most_common_option(
        dashboard_df["room_type"] if dashboard_df is not None else None,
        room_options,
    )
    default_property_index = most_common_option(
        dashboard_df["property_type"] if dashboard_df is not None else None,
        property_options,
    )
    default_neighbourhood_index = most_common_option(
        dashboard_df["neighbourhood_cleansed"] if dashboard_df is not None else None,
        neighbourhood_options,
    )

    selected_neighbourhood = st.selectbox(
        "Bangkok neighbourhood",
        options=neighbourhood_options,
        index=default_neighbourhood_index,
        help="A representative median latitude and longitude are inferred from listings in the selected neighbourhood.",
    )
    default_lat, default_lon = get_neighbourhood_centroid(selected_neighbourhood)
    st.caption(
        f"Location reference for {selected_neighbourhood}: {default_lat:.5f}, {default_lon:.5f} "
        "(median listing coordinates in this neighbourhood)."
    )

    with st.expander("Advanced location settings", expanded=False):
        use_custom_coordinates = st.checkbox("Manually adjust coordinates", value=False)
        if use_custom_coordinates:
            location_col1, location_col2 = st.columns(2)
            with location_col1:
                latitude = st.number_input("Latitude", min_value=13.50, max_value=14.05, value=float(default_lat), format="%.5f")
            with location_col2:
                longitude = st.number_input("Longitude", min_value=100.20, max_value=101.00, value=float(default_lon), format="%.5f")
        else:
            latitude, longitude = default_lat, default_lon

    with st.form("prediction_form", clear_on_submit=False):
        st.subheader("Property characteristics")
        left, right = st.columns(2)
        with left:
            accommodates = st.number_input("Guests accommodated", min_value=1, max_value=30, value=2, step=1)
            bedrooms = st.number_input("Bedrooms", min_value=0, max_value=30, value=1, step=1)
            beds = st.number_input("Beds", min_value=0, max_value=50, value=1, step=1)
            bathroom_count = st.number_input("Bathrooms", min_value=0.0, max_value=30.0, value=1.0, step=0.5)
            minimum_nights = st.number_input("Minimum nights", min_value=1, max_value=365, value=1, step=1)
        with right:
            number_of_reviews = st.number_input("Number of reviews", min_value=0, max_value=100000, value=10, step=1)
            has_rating = st.checkbox("This listing has a guest rating", value=True)
            review_scores_rating = st.slider("Review rating", min_value=0.0, max_value=5.0, value=4.8, step=0.1, disabled=not has_rating)
            availability_365 = st.number_input("Availability in next 365 days", min_value=0, max_value=365, value=180, step=1)
            host_superhost_label = st.selectbox("Host is Superhost", ["No", "Yes"])

        st.subheader("Listing type")
        type_col1, type_col2 = st.columns(2)
        with type_col1:
            room_type = st.selectbox("Room type", room_options, index=default_room_index)
        with type_col2:
            property_type = st.selectbox("Property type", property_options, index=default_property_index)

        submitted = st.form_submit_button("Predict nightly price", type="primary", width="stretch")

    if submitted:
        input_row = {
            "accommodates": accommodates,
            "bedrooms": bedrooms,
            "beds": beds,
            "bathroom_count": bathroom_count,
            "minimum_nights": minimum_nights,
            "number_of_reviews": number_of_reviews,
            "review_scores_rating": review_scores_rating if has_rating else np.nan,
            "latitude": latitude,
            "longitude": longitude,
            "availability_365": availability_365,
            "room_type": room_type,
            "property_type": property_type,
            "neighbourhood_cleansed": selected_neighbourhood,
            "host_is_superhost": "t" if host_superhost_label == "Yes" else "f",
        }

        try:
            input_df = pd.DataFrame([input_row]).reindex(columns=feature_columns)
            prediction_log = float(pipeline.predict(input_df)[0])
            prediction = max(float(np.expm1(prediction_log)), 0.0)

            st.divider()
            st.subheader("Prediction result")
            st.markdown(
                f'<div class="result-card"><div class="result-label">ESTIMATED NIGHTLY ASKING PRICE</div>'
                f'<div class="result-value">{money(prediction)}</div>'
                f'<div class="result-sub">{selected_neighbourhood} · {room_type} · {property_type}</div></div>',
                unsafe_allow_html=True,
            )

            if dashboard_df is not None and not dashboard_df.empty:
                local_data = dashboard_df.loc[
                    dashboard_df["neighbourhood_cleansed"].astype(str).eq(str(selected_neighbourhood))
                ]
                local_median = float(local_data["price_thb"].median()) if not local_data.empty else np.nan
                same_type_data = local_data.loc[local_data["room_type"].astype(str).eq(str(room_type))] if not local_data.empty else local_data
                same_type_median = float(same_type_data["price_thb"].median()) if not same_type_data.empty else np.nan
                overall_median = float(dashboard_df["price_thb"].median())
                percentile = float((dashboard_df["price_thb"] <= prediction).mean() * 100)

                context_cols = st.columns(3)
                with context_cols[0]:
                    render_kpi("Bangkok dataset median", money(overall_median))
                with context_cols[1]:
                    render_kpi(f"{selected_neighbourhood} median", money(local_median))
                with context_cols[2]:
                    render_kpi(f"{room_type} · local median", money(same_type_median))
                st.caption(f"The estimate is around the {percentile:.0f}th percentile of valid listing prices in the full dataset. Percentile is a descriptive comparison, not a confidence interval.")

            st.info("This is a model-based estimate of the listing's nightly asking price, not a guaranteed booking price or a live market quote.")
            with st.expander("View submitted property profile"):
                display_input = input_df.copy()
                st.dataframe(display_input, width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    st.warning(
        "Model limitation: the recorded hold-out test R² is "
        f"{OPTIMIZED_METRICS['Test R²']:.4f}. The optimized model ranked best among the tested candidates, but its explanatory power remains limited. Treat estimates as an academic prototype rather than a pricing or booking decision tool."
    )


# ============================================================
# PAGE 3 — MODEL INSIGHTS
# ============================================================
else:
    render_page_header(
        "MODEL TRANSPARENCY",
        "Model Insights & Evaluation",
        "Review the selected model, hold-out performance, cross-validation results, tuned parameters, and the features that contribute to its predictions.",
    )

    st.subheader("Recorded model performance")
    metric_cols = st.columns(4)
    with metric_cols[0]:
        render_kpi("Hold-out MAE", money(OPTIMIZED_METRICS["Test MAE (THB)"]), "Lower is better")
    with metric_cols[1]:
        render_kpi("Hold-out RMSE", money(OPTIMIZED_METRICS["Test RMSE (THB)"]), "Penalizes large errors")
    with metric_cols[2]:
        render_kpi("Hold-out R²", f"{OPTIMIZED_METRICS['Test R²']:.4f}", "Higher is better")
    with metric_cols[3]:
        render_kpi("3-fold CV MAE", money(OPTIMIZED_METRICS["CV MAE (THB)"]), "Training-set cross-validation")

    st.subheader("Baseline vs optimized model")
    benchmark = pd.DataFrame(
        [
            {
                "Model": "Baseline Random Forest",
                "CV MAE (THB)": BASELINE_METRICS["CV MAE (THB)"],
                "Hold-out MAE (THB)": BASELINE_METRICS["Test MAE (THB)"],
                "Hold-out RMSE (THB)": BASELINE_METRICS["Test RMSE (THB)"],
                "Hold-out R²": BASELINE_METRICS["Test R²"],
            },
            {
                "Model": "Optimized Random Forest",
                "CV MAE (THB)": OPTIMIZED_METRICS["CV MAE (THB)"],
                "Hold-out MAE (THB)": OPTIMIZED_METRICS["Test MAE (THB)"],
                "Hold-out RMSE (THB)": OPTIMIZED_METRICS["Test RMSE (THB)"],
                "Hold-out R²": OPTIMIZED_METRICS["Test R²"],
            },
        ]
    )
    improvement = (
        (BASELINE_METRICS["Test MAE (THB)"] - OPTIMIZED_METRICS["Test MAE (THB)"])
        / BASELINE_METRICS["Test MAE (THB)"] * 100
    )
    st.dataframe(
        benchmark.style.format(
            {
                "CV MAE (THB)": "{:,.2f}",
                "Hold-out MAE (THB)": "{:,.2f}",
                "Hold-out RMSE (THB)": "{:,.2f}",
                "Hold-out R²": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(f"The optimized model reduced hold-out MAE by {improvement:.2f}% compared with the baseline Random Forest in the recorded evaluation.")

    st.divider()
    model_col, params_col = st.columns([1, 1.25])
    with model_col:
        st.subheader("Selected model")
        st.markdown(f"### {model_name}")
        st.caption(f"Dataset snapshot: {dataset_snapshot}")
        st.markdown(
            "The final deployment pipeline uses the original 14 input features. "
            "The six experimental engineered features were not retained because they did not produce a material cross-validation improvement."
        )
    with params_col:
        st.subheader("Tuned hyperparameters")
        params = bundle.get("best_parameters", {})
        if params:
            display_params = {
                key: value for key, value in params.items()
                if key not in {"random_state", "n_jobs"}
            }
            params_df = pd.DataFrame(
                {"Parameter": list(display_params.keys()), "Selected value": [str(v) for v in display_params.values()]}
            )
            st.dataframe(params_df, width="stretch", hide_index=True, height=220)
            st.caption("random_state and n_jobs are reproducibility and execution settings, not tuning choices.")
        else:
            st.info("Hyperparameter metadata is not present in this model bundle.")

    st.divider()
    st.subheader("Feature importance")
    st.markdown(
        '<div class="section-caption">Impurity-based importance shows how the fitted Random Forest uses transformed input features when building its trees. It does not measure causation.</div>',
        unsafe_allow_html=True,
    )
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        regressor = pipeline.named_steps["regressor"]
        if hasattr(regressor, "feature_importances_"):
            feature_names = preprocessor.get_feature_names_out()
            importance_df = pd.DataFrame(
                {"Feature": [pretty_feature_name(x) for x in feature_names], "Importance": regressor.feature_importances_}
            ).sort_values("Importance", ascending=False).head(12)
            display_importance = importance_df.copy()
            display_importance["Importance (%)"] = (display_importance.pop("Importance") * 100).round(2)
            importance_chart_spec = {
                "mark": {"type": "bar", "color": "#FF3D8B", "cornerRadiusEnd": 4},
                "encoding": {
                    "y": {
                        "field": "Feature", "type": "nominal",
                        "sort": {"field": "Importance (%)", "order": "descending"},
                        "axis": {"title": None, "labelColor": "#FFFFFF", "labelFontSize": 11, "labelLimit": 185, "domain": False, "ticks": False},
                    },
                    "x": {
                        "field": "Importance (%)", "type": "quantitative",
                        "axis": {"title": "Importance (%)", "format": ".0f", "labelColor": "#FFFFFF", "titleColor": "#FFFFFF", "gridColor": "#304169"},
                        "scale": {"zero": True},
                    },
                    "tooltip": [
                        {"field": "Feature", "type": "nominal"},
                        {"field": "Importance (%)", "type": "quantitative", "format": ".2f", "title": "Importance (%)"},
                    ],
                },
                "config": vega_chart_config(),
            }
            importance_col, table_col = st.columns([1.25, 1])
            with importance_col:
                st.vega_lite_chart(
                    display_importance[["Feature", "Importance (%)"]], importance_chart_spec,
                    width="stretch", height=430, theme=None,
                    alt="Top transformed features ranked by impurity-based importance in the optimized Random Forest",
                )
            with table_col:
                st.dataframe(display_importance, width="stretch", hide_index=True, height=430)
        else:
            st.info("Feature importance is not available for the loaded estimator.")
    except Exception as exc:
        st.info(f"Feature importance could not be displayed: {exc}")

    st.divider()
    st.subheader("Permutation importance")
    st.markdown(
        '<div class="section-caption">Permutation importance measures the increase in MAE (THB) when one input feature is shuffled. Larger positive values indicate that disrupting the feature reduced predictive performance in the recorded hold-out analysis.</div>',
        unsafe_allow_html=True,
    )
    permutation_df = pd.DataFrame(
        PERMUTATION_IMPORTANCE,
        columns=["Feature", "MAE increase (THB)", "Std. deviation"],
    )
    permutation_df["Feature"] = permutation_df["Feature"].map(pretty_feature_name)
    # Display the ten strongest positive MAE increases (not the ten smallest values).
    permutation_chart = (
        permutation_df.nlargest(10, "MAE increase (THB)")
        .sort_values("MAE increase (THB)", ascending=False)
    )
    permutation_chart_spec = {
        "mark": {"type": "bar", "color": "#FF3D8B", "cornerRadiusEnd": 4},
        "encoding": {
            "y": {
                "field": "Feature", "type": "nominal",
                "sort": {"field": "MAE increase (THB)", "order": "descending"},
                "axis": {"title": None, "labelColor": "#FFFFFF", "labelFontSize": 11, "labelLimit": 185, "domain": False, "ticks": False},
            },
            "x": {
                "field": "MAE increase (THB)", "type": "quantitative",
                "axis": {"title": "MAE increase (THB)", "format": ",.0f", "labelColor": "#FFFFFF", "titleColor": "#FFFFFF", "gridColor": "#304169"},
                "scale": {"zero": True},
            },
            "tooltip": [
                {"field": "Feature", "type": "nominal"},
                {"field": "MAE increase (THB)", "type": "quantitative", "format": ",.2f"},
                {"field": "Std. deviation", "type": "quantitative", "format": ",.2f"},
            ],
        },
        "config": vega_chart_config(),
    }
    perm_col, perm_table_col = st.columns([1.2, 1])
    with perm_col:
        st.vega_lite_chart(
            permutation_chart, permutation_chart_spec, width="stretch", height=440, theme=None,
            alt="Top ten recorded permutation importance values, ranked by increase in hold-out mean absolute error after shuffling each feature",
        )
    with perm_table_col:
        st.dataframe(
            permutation_df.head(14).style.format(
                {"MAE increase (THB)": "{:,.2f}", "Std. deviation": "{:,.2f}"}
            ),
            width="stretch",
            hide_index=True,
            height=440,
        )
    st.caption("Values are recorded from the optimized Random Forest permutation-importance run in the project notebook; they are not recalculated by the web app.")

    st.warning(
        "Interpretation note: the hold-out R² is low (" + f"{OPTIMIZED_METRICS['Test R²']:.4f}" + "). "
        "Although the optimized model ranked best among the tested candidates, it explains only a small share of test-set price variation. "
        "Treat this application as an academic prototype, not a reliable pricing or booking decision tool."
    )


# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------
st.divider()
st.caption(
    "IS388 Data Analysis Final Project · Group 7 · Bangkok Airbnb Listing Price Analytics · "
    f"Dataset snapshot: {dataset_snapshot}"
)
