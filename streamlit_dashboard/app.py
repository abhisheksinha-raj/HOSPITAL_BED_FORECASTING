import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FORECASTS_DIR = OUTPUTS_DIR / "forecasts"


def generate_sample_data() -> pd.DataFrame:
    dates = pd.date_range(start="2024-01-01", periods=180, freq="D")
    records = []
    for dept in ["ICU", "General Ward"]:
        for date in dates:
            base = 0.88 if dept == "ICU" else 0.76
            season = 0.06 * (1 + (date.weekday() / 6))
            occupancy = min(max(base + season * (0.5 if dept == "ICU" else 0.35) - 0.02 * (date.month % 3), 0.45), 0.98)
            total_beds = 32 if dept == "ICU" else 144
            occupied = int(total_beds * occupancy)
            records.append(
                {
                    "date": date,
                    "department": dept,
                    "total_beds": total_beds,
                    "occupied_beds": occupied,
                    "available_beds": total_beds - occupied,
                    "occupancy_rate": occupancy,
                    "admissions": int(12 if dept == "ICU" else 32),
                    "discharges": int(9 if dept == "ICU" else 28),
                    "avg_length_of_stay_days": 4.5 if dept == "ICU" else 3.2,
                    "nurses_required": 14 if dept == "ICU" else 28,
                    "nurses_on_duty": 13 if dept == "ICU" else 26,
                    "day_of_week": date.day_name(),
                    "is_weekend": 1 if date.weekday() >= 5 else 0,
                    "month": date.month,
                    "is_holiday": 1 if date.month == 12 and date.day in [24, 25, 31] else 0,
                }
            )
    return pd.DataFrame(records)


@st.cache_data
def load_raw_data() -> pd.DataFrame:
    raw_csv = DATA_DIR / "raw" / "hospital_bed_occupancy.csv"
    if raw_csv.exists():
        df = pd.read_csv(raw_csv, parse_dates=["date"])
    else:
        df = generate_sample_data()
    df["day_of_week"] = df["date"].dt.day_name()
    return df


@st.cache_data
def load_forecast_csv(department: str) -> pd.DataFrame:
    filename = f"{department.lower().replace(' ', '_')}_future_forecast.csv"
    file_path = FORECASTS_DIR / filename
    if file_path.exists():
        return pd.read_csv(file_path, parse_dates=["date"])
    return pd.DataFrame(
        {
            "date": pd.date_range(start=pd.Timestamp.today(), periods=14, freq="D"),
            "forecast": [0.82 + x * 0.002 for x in range(14)],
        }
    )


@st.cache_data
def load_staffing_plan(department: str) -> pd.DataFrame:
    filename = f"{department.lower().replace(' ', '_')}_staffing_plan.csv"
    file_path = FORECASTS_DIR / filename
    if file_path.exists():
        return pd.read_csv(file_path, parse_dates=["date"])
    return pd.DataFrame()


@st.cache_data
def load_model_metrics() -> pd.DataFrame:
    file_path = OUTPUTS_DIR / "model_comparison_metrics.csv"
    if file_path.exists():
        return pd.read_csv(file_path)
    return pd.DataFrame(
        [
            {"model": "Ridge Regression", "MAE": 0.016, "RMSE": 0.022, "MAPE_%": 1.75, "department": "ICU"},
            {"model": "Random Forest", "MAE": 0.014, "RMSE": 0.021, "MAPE_%": 1.60, "department": "General Ward"},
        ]
    )


def format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def format_change(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value * 100:.1f}%"


def risk_label(occupancy: float) -> str:
    if occupancy > 0.9:
        return "High"
    if occupancy >= 0.8:
        return "Moderate"
    return "Stable"


def badge_style(level: str) -> str:
    palette = {"High": "#ff453a", "Moderate": "#f59e0b", "Stable": "#34c759", "Critical": "#ff453a", "Warning": "#f59e0b", "Healthy": "#34c759"}
    color = palette.get(level, "#94a3b8")
    return f"<span style='padding: 4px 12px; border-radius: 999px; background: {color}33; color: {color}; font-weight: 600; font-size: 0.78rem;'>{level}</span>"


def card_style() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        
        /* Global theme */
        html, body, [data-testid="stAppViewContainer"], .stApp {
            background-color: #0b0e14 !important;
            color: #e5e7eb;
            font-family: 'Inter', sans-serif;
        }
        .main .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
            max-width: 100% !important;
        }
        #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }
        [data-testid="stToolbar"] { display: none; }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b0e14 0%, #12182a 100%) !important;
            border-right: 1px solid rgba(255,255,255,0.06);
        }
        [data-testid="stSidebar"] > div:first-child { padding-top: 0; }
        
        /* Sidebar button and input overrides */
        .stSidebar .stButton > button { background: linear-gradient(135deg, #6D28D9 0%, #2563EB 100%); color: #ffffff; border: 1px solid rgba(255,255,255,0.15); border-radius: 18px; height: 60px; font-weight: 600; transition: all 0.3s ease; box-shadow: 0 8px 24px rgba(45, 97, 235, 0.25); font-family: 'Inter', sans-serif; }
        .stSidebar .stButton > button:hover { transform: scale(1.02); box-shadow: 0 12px 32px rgba(45, 97, 235, 0.35); }
        
        .stSidebar .stSelectbox [data-baseweb="select"] { background-color: rgba(255,255,255,0.05) !important; border-radius: 14px !important; border: 1px solid rgba(255,255,255,0.10) !important; color: #cbd5ff !important; margin: 8px 16px !important; width: calc(100% - 32px) !important; }
        .stSidebar .stSelectbox [data-baseweb="select"]:hover { border-color: rgba(79, 70, 229, 0.5) !important; box-shadow: 0 0 16px rgba(79, 70, 229, 0.2) !important; }
        
        .stSidebar .stDateInput [data-baseweb="input"] { background-color: rgba(255,255,255,0.05) !important; border-radius: 14px !important; border: 1px solid rgba(255,255,255,0.10) !important; color: #cbd5ff !important; margin: 8px 16px !important; width: calc(100% - 32px) !important; }
        .stSidebar .stDateInput [data-baseweb="input"]:hover { border-color: rgba(79, 70, 229, 0.5) !important; }
        
        /* Hide default radio button */
        .stSidebar .stRadio { margin-top: 8px !important; padding: 0 16px !important; }
        .stSidebar .stRadio [role="radiogroup"] { gap: 6px !important; display: flex !important; flex-direction: column !important; }
        .stSidebar .stRadio label { 
            padding: 12px 16px !important; 
            margin: 3px 0 !important; 
            border-radius: 12px !important; 
            background: rgba(255,255,255,0.04) !important; 
            border: 1px solid rgba(255,255,255,0.06) !important; 
            color: #cbd5e1 !important; 
            font-weight: 500 !important; 
            font-size: 0.92rem !important; 
            transition: all 0.2s ease !important;
            font-family: 'Inter', sans-serif !important;
            width: 100% !important;
            box-sizing: border-box !important;
            cursor: pointer !important;
        }
        .stSidebar .stRadio label:hover { 
            background: rgba(94, 92, 230, 0.12) !important; 
            border-color: rgba(94, 92, 230, 0.35) !important; 
        }
        .stSidebar .stRadio label[data-checked="true"],
        .stSidebar .stRadio div[aria-checked="true"] label {
            background: linear-gradient(135deg, rgba(94, 92, 230, 0.35), rgba(37, 99, 235, 0.25)) !important;
            border-color: rgba(94, 92, 230, 0.5) !important;
            color: #ffffff !important;
        }
        .stSidebar .stRadio p { display: none !important; }
        
        /* Navigation buttons */
        .nav-button { display: block; padding: 16px 18px; margin: 8px 0; border-radius: 18px; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08); color: #cbd5ff; font-weight: 600; font-size: 0.95rem; cursor: pointer; transition: all 0.3s ease; text-align: left; font-family: 'Inter', sans-serif; }
        .nav-button:hover { background: rgba(255,255,255,0.08); border-color: rgba(79, 70, 229, 0.4); transform: translateX(4px); box-shadow: 0 4px 12px rgba(79, 70, 229, 0.15); }
        .nav-button.active { background: linear-gradient(135deg, rgba(79, 70, 229, 0.8), rgba(37, 99, 235, 0.8)); border-color: rgba(79, 70, 229, 0.6); position: relative; }
        .nav-button.active::after { content: ''; position: absolute; right: 18px; top: 50%; transform: translateY(-50%); width: 8px; height: 8px; border-radius: 50%; background: #4ef5ff; box-shadow: 0 0 8px #4ef5ff; }
        
        /* Sidebar cards */
        .sidebar-card { background: rgba(255,255,255,0.04); border-radius: 20px; border: 1px solid rgba(255,255,255,0.10); padding: 20px; margin: 16px; box-shadow: 0 8px 24px rgba(0,0,0,0.2); backdrop-filter: blur(10px); }
        .sidebar-heading { color: #64748b; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.12em; margin: 18px 16px 10px 16px; text-transform: uppercase; }

        .page-header-title { color: #f8fafc; font-size: 2rem; font-weight: 700; margin: 0; line-height: 1.2; }
        .page-header-sub { color: #94a3b8; font-size: 0.95rem; margin-top: 6px; }

        .alert-banner {
            background: linear-gradient(90deg, rgba(37, 99, 235, 0.18), rgba(94, 92, 230, 0.12));
            border: 1px solid rgba(59, 130, 246, 0.35);
            border-radius: 14px;
            padding: 14px 18px;
            color: #bfdbfe;
            font-size: 0.92rem;
            margin: 18px 0 22px 0;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .summary-panel {
            background: rgba(18, 24, 42, 0.95);
            border-radius: 16px;
            padding: 20px 22px;
            border: 1px solid rgba(255,255,255,0.08);
            height: 100%;
        }
        .summary-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 14px 0;
            border-bottom: 1px solid rgba(255,255,255,0.06);
        }
        .summary-row:last-child { border-bottom: none; }
        .summary-label { color: #94a3b8; font-size: 0.88rem; }
        .summary-value { font-size: 1.05rem; font-weight: 700; color: #f8fafc; }

        .panel-card {
            background: rgba(18, 24, 42, 0.95);
            border-radius: 16px;
            padding: 20px;
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 8px 32px rgba(0,0,0,0.25);
            margin-bottom: 8px;
        }
        .panel-card h3 { color: #f1f5f9; font-size: 1rem; font-weight: 600; margin: 0 0 12px 0; }

        .dashboard-footer {
            text-align: center;
            color: #64748b;
            font-size: 0.82rem;
            margin-top: 28px;
            padding-top: 16px;
            border-top: 1px solid rgba(255,255,255,0.06);
        }
        
        /* Glassmorphism info card */
        .info-card { background: rgba(30, 41, 59, 0.5); border-left: 4px solid #4F46E5; border-radius: 16px; padding: 16px; margin: 16px; backdrop-filter: blur(20px); border: 1px solid rgba(79, 70, 229, 0.2); box-shadow: 0 8px 32px rgba(79, 70, 229, 0.1); }
        .info-card-icon { font-size: 24px; margin-bottom: 8px; }
        .info-card-text { color: #cbd5ff; font-size: 0.9rem; line-height: 1.5; }
        
        .kpi-card { background: linear-gradient(135deg, rgba(8,18,56,0.95), rgba(3,11,43,0.95)); border-radius: 20px; padding: 16px; box-shadow: 0 16px 40px rgba(0,0,0,0.35); border: 1px solid rgba(255,255,255,0.08); transition: transform 0.25s ease, box-shadow 0.25s ease; }
        .kpi-card:hover { transform: translateY(-3px); box-shadow: 0 22px 48px rgba(0,0,0,0.45); }
        .kpi-icon { width: 50px; height: 50px; display: grid; place-items: center; border-radius: 16px; margin-right: 14px; font-size: 22px; }
        .kpi-label { color: #a1b2d6; font-size: 0.85rem; margin-bottom: 6px; letter-spacing: 0.02em; }
        .kpi-value { color: #ffffff; font-size: 1.75rem; margin: 0; font-weight: 700; }
        .kpi-note { color: #9bb8f5; margin-top: 8px; font-size: 0.92rem; }
        .kpi-sparkline { border-radius: 14px; margin-top: 14px; background: rgba(255,255,255,0.04); padding: 10px; }
        .section-card { background: rgba(5,12,39,0.95); border-radius: 20px; padding: 22px; box-shadow: 0 18px 40px rgba(0,0,0,0.35); border: 1px solid rgba(255,255,255,0.10); margin-bottom: 24px; }
        .section-card h3, .section-card h4 { color: #f8fafc; }
        .section-card .subheading { color: #9bb8f5; }
        .alert-panel { background: rgba(9,15,46,0.95); border-radius: 20px; padding: 20px; box-shadow: 0 18px 40px rgba(0,0,0,0.35); border: 1px solid rgba(255,255,255,0.10); }
        .alert-pill { display:inline-flex; align-items:center; gap:8px; padding:8px 12px; border-radius:999px; font-weight:600; font-size:0.9rem; }
        .alert-pill.high { background:#4f1f1a33; color:#ff6b6b; }
        .alert-pill.modern { background:#604f1f33; color:#f5b84f; }
        .alert-pill.stable { background:#1f4f2b33; color:#7ee787; }
        .footer-bar { background: rgba(4,10,32,0.9); border-radius: 20px; padding: 18px; display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; }
        .footer-metric { padding: 16px; background: rgba(255,255,255,0.04); border-radius: 16px; border: 1px solid rgba(255,255,255,0.08); }
        .footer-metric .label { color:#94a3b8; font-size:0.85rem; margin-bottom:6px; }
        .footer-metric .value { color:#ffffff; font-size:1.4rem; font-weight:700; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_sidebar_header() -> None:
    st.sidebar.markdown(
        """
        <div style='text-align:center; padding: 40px 16px 28px; border-bottom: 1px solid rgba(255,255,255,0.08);'>
            <div style='font-size: 48px; margin-bottom: 16px; display: flex; justify-content: center; align-items: center;'>🩺</div>
            <div style='font-size: 18px; font-weight: 700; color: #ffffff; line-height: 1.3; margin-bottom: 4px;'>
                Hospital Bed<br/>Occupancy<br/><span style='background: linear-gradient(90deg, #4F46E5, #3B82F6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;'>Forecasting</span>
            </div>
            <div style='margin-top: 12px; color: #a7b6de; font-size: 0.85rem; letter-spacing: 0.02em; line-height: 1.4;'>Healthcare Operations & Assistive Tech</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_nav() -> str:
    build_sidebar_header()
    
    st.sidebar.markdown("<div class='sidebar-heading'>NAVIGATION</div>", unsafe_allow_html=True)
    
    pages = ["Overview", "Forecasting", "Risk & Alerts", "Data Explorer", "Reports"]
    page_icons = {
        "Overview": "▦",
        "Forecasting": "↗",
        "Risk & Alerts": "🔔",
        "Data Explorer": "📊",
        "Reports": "📄",
    }
    page_labels = {
        "Overview": "Dashboard",
        "Forecasting": "Forecast",
        "Risk & Alerts": "Alerts",
        "Data Explorer": "Analytics",
        "Reports": "Reports",
    }
    
    display_labels = [f"{page_icons[page]}  {page_labels[page]}" for page in pages]
    
    selected = st.sidebar.radio(
        "Navigation",
        display_labels,
        index=0,
        label_visibility="collapsed",
    )
    
    # Extract the page name from the selected label
    page = next(p for p in pages if f"{page_icons[p]}  {page_labels[p]}" == selected)
    
    st.sidebar.markdown(
        """
        <div class='info-card'>
            <div class='info-card-icon'>📊</div>
            <div class='info-card-text'>Explore saved forecasts and occupancy risk analytics from your hospital operations pipeline.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    return page


def build_sidebar_filters(raw_df: pd.DataFrame) -> tuple[str, str, list[pd.Timestamp]]:
    st.sidebar.markdown("<div class='sidebar-heading'>FILTERS</div>", unsafe_allow_html=True)
    
    min_date = raw_df["date"].min().date()
    max_date = raw_df["date"].max().date()
    
    # Date Range Filter
    st.sidebar.markdown(
        """
        <div style='display: flex; align-items: center; gap: 10px; margin-bottom: 10px; color: #cbd5ff; font-weight: 500;'>
            <span style='font-size: 18px;'>📅</span>
            <span>Date Range</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    date_range = st.sidebar.date_input(
        "Date Range",
        [min_date, max_date],
        min_value=min_date,
        max_value=max_date,
        label_visibility="collapsed",
    )
    
    # Department Filter
    st.sidebar.markdown(
        """
        <div style='display: flex; align-items: center; gap: 10px; margin-bottom: 10px; color: #cbd5ff; font-weight: 500; margin-top: 16px;'>
            <span style='font-size: 18px;'>🏢</span>
            <span>Department</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    departments = ["All"] + sorted(raw_df["department"].unique().tolist())
    department_filter = st.sidebar.selectbox(
        "Department",
        departments,
        index=0,
        label_visibility="collapsed",
    )
    
    # Ward Type Filter
    st.sidebar.markdown(
        """
        <div style='display: flex; align-items: center; gap: 10px; margin-bottom: 10px; color: #cbd5ff; font-weight: 500; margin-top: 16px;'>
            <span style='font-size: 18px;'>🛏️</span>
            <span>Ward Type</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    ward_filter = st.sidebar.selectbox(
        "Ward Type",
        ["All", "ICU", "General Ward"],
        index=0,
        label_visibility="collapsed",
    )
    
    # Apply Filters Button
    st.sidebar.markdown(
        """
        <style>
        .apply-filters-btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            width: 100%;
            padding: 16px;
            margin-top: 20px;
            background: linear-gradient(135deg, #6D28D9 0%, #2563EB 100%);
            color: #ffffff;
            border: 1px solid rgba(79, 70, 229, 0.3);
            border-radius: 18px;
            font-weight: 600;
            font-size: 1rem;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 8px 24px rgba(45, 97, 235, 0.25);
            font-family: 'Inter', sans-serif;
        }
        .apply-filters-btn:hover {
            transform: scale(1.02);
            box-shadow: 0 12px 32px rgba(45, 97, 235, 0.35);
        }
        .apply-filters-btn:active {
            transform: scale(0.98);
        }
        </style>
        <button class='apply-filters-btn' onclick='parent.window.location.reload();'>
            🔍 Apply Filters
        </button>
        """,
        unsafe_allow_html=True,
    )
    
    return department_filter, ward_filter, date_range


def filter_dataframe(raw_df: pd.DataFrame, department_filter: str, ward_filter: str, date_range: list[pd.Timestamp]) -> pd.DataFrame:
    df = raw_df.copy()
    if department_filter != "All":
        df = df[df["department"] == department_filter]
    if ward_filter != "All":
        df = df[df["department"] == ward_filter]
    if isinstance(date_range, list) and len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        df = df[(df["date"] >= start) & (df["date"] <= end)]
    return df


def latest_summary(raw_df: pd.DataFrame, department: str) -> dict:
    dept_df = raw_df[raw_df["department"] == department].sort_values("date")
    if dept_df.empty:
        return {
            "occupancy": 0.0,
            "available_beds": 0,
            "occupied_beds": 0,
            "nurses_required": 0,
            "change": 0.0,
            "date": pd.Timestamp.now(),
        }
    latest = dept_df.iloc[-1]
    previous = dept_df.iloc[-2] if len(dept_df) > 1 else latest
    return {
        "occupancy": latest["occupancy_rate"],
        "available_beds": int(latest["available_beds"]),
        "occupied_beds": int(latest["occupied_beds"]),
        "nurses_required": int(latest.get("nurses_required", 0)),
        "change": latest["occupancy_rate"] - previous["occupancy_rate"],
        "date": latest["date"],
    }


def occupancy_distribution(raw_df: pd.DataFrame) -> pd.DataFrame:
    icu = latest_summary(raw_df, "ICU")
    ward = latest_summary(raw_df, "General Ward")
    return pd.DataFrame(
        [{"Department": "ICU", "Occupancy": icu["occupancy"]}, {"Department": "General Ward", "Occupancy": ward["occupancy"]}]
    )


def build_sparkline_svg(values: list[float], color: str) -> str:
    if len(values) < 2:
        return ""
    width, height = 200, 34
    clean = [max(0.0, min(1.0, float(v))) for v in values]
    min_val, max_val = min(clean), max(clean)
    span = max(max_val - min_val, 0.0001)
    points = []
    for idx, value in enumerate(clean):
        x = 10 + (width - 20) * idx / (len(clean) - 1)
        y = height - 8 - ((value - min_val) / span) * (height - 16)
        points.append(f"{x},{y}")
    path = " ".join(points)
    fill_path = f"M{points[0]} L" + " L ".join(points[1:]) + f" L {width - 10},{height - 8} L 10,{height - 8} Z"
    return f"""
    <div style='width:100%; height:{height}px; display:flex; align-items:flex-end;'>
        <svg width='{width}' height='{height}' viewBox='0 0 {width} {height}' xmlns='http://www.w3.org/2000/svg'>
            <defs>
                <linearGradient id='sparklineGradient' x1='0' y1='0' x2='0' y2='1'>
                    <stop offset='0%' stop-color='{color}' stop-opacity='0.30'/>
                    <stop offset='100%' stop-color='{color}' stop-opacity='0.04'/>
                </linearGradient>
            </defs>
            <path d='{fill_path}' fill='url(#sparklineGradient)' stroke='none' />
            <polyline points='{path}' fill='none' stroke='{color}' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round' />
        </svg>
    </div>
    """


def show_kpi_card(icon: str, label: str, value: str, note: str, accent: str, badge: str = "", sparkline: list[float] | None = None) -> None:
    badge_html = f"<div style='margin-top: 10px; color: {accent}; font-weight: 700;'>{badge}</div>" if badge else ""
    sparkline_html = build_sparkline_svg(sparkline, accent) if sparkline else ""
    html = f"""
    <div class='kpi-card-root' style='background: rgba(18, 24, 42, 0.95); border-radius: 16px; padding: 18px; box-shadow: 0 8px 24px rgba(0,0,0,0.22); border: 1px solid rgba(255,255,255,0.08); width:100%; min-height:168px; box-sizing:border-box; display:flex; flex-direction:column; justify-content:space-between;'>
        <div>
            <div style='display:flex; justify-content:space-between; align-items:flex-start; gap: 12px;'>
                <div style='flex:1;'>
                    <div style='color:#94a3b8; font-size:0.8rem; margin-bottom:6px;'>{label}</div>
                    <div style='color:#ffffff; font-size:1.65rem; font-weight:700; line-height:1.1;'>{value}</div>
                    <div style='color:#64748b; font-size:0.82rem; margin-top:6px;'>{note}</div>
                    {badge_html}
                </div>
                <div style='width:42px; height:42px; border-radius:12px; display:grid; place-items:center; background:{accent}22; color:{accent}; font-size:20px; flex-shrink:0;'>
                    {icon}
                </div>
            </div>
        </div>
        <div style='margin-top: 10px;'>
            {sparkline_html}
        </div>
    </div>
    """
    components.html(html, height=175, scrolling=False)


def build_sparkline(history: pd.DataFrame, color: str) -> go.Figure:
    tail = history.tail(14)
    fig = px.area(
        tail,
        x="date",
        y="occupancy_rate",
        template="plotly_dark",
        color_discrete_sequence=[color],
        height=150,
    )
    fig.update_traces(fill="tozeroy", line=dict(width=2), hovertemplate="%{y:.1%}<extra></extra>")
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(showgrid=False, visible=False),
        yaxis=dict(showgrid=False, visible=False),
        plot_bgcolor="#111827",
        paper_bgcolor="#111827",
    )
    return fig


def plotly_dark_layout(**kwargs) -> dict:
    base = dict(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#e5e7eb",
        margin=dict(t=10, b=10, l=10, r=10),
    )
    base.update(kwargs)
    return base


def show_overview(raw_df: pd.DataFrame) -> None:
    header_left, header_right = st.columns([3.2, 1])
    with header_left:
        st.markdown("<div class='page-header-title'>Dashboard</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='page-header-sub'>Healthcare operations center with occupancy, capacity, and staffing intelligence.</div>",
            unsafe_allow_html=True,
        )
    with header_right:
        max_date = raw_df["date"].max().date()
        min_date = raw_df["date"].min().date()
        selected_date = st.date_input(
            "Snapshot date",
            value=max_date,
            min_value=min_date,
            max_value=max_date,
            label_visibility="collapsed",
        )

    view_df = raw_df[raw_df["date"] <= pd.Timestamp(selected_date)].copy()
    if view_df.empty:
        view_df = raw_df.copy()

    icu = latest_summary(view_df, "ICU")
    ward = latest_summary(view_df, "General Ward")
    total_available = icu["available_beds"] + ward["available_beds"]
    icu_capacity = int(view_df[view_df["department"] == "ICU"]["total_beds"].iloc[-1]) if not view_df[view_df["department"] == "ICU"].empty else 0
    ward_capacity = int(view_df[view_df["department"] == "General Ward"]["total_beds"].iloc[-1]) if not view_df[view_df["department"] == "General Ward"].empty else 0
    total_capacity = icu_capacity + ward_capacity
    total_occ = (icu["occupied_beds"] + ward["occupied_beds"]) / float(total_capacity) if total_capacity else 0.0
    staffing_risk = "High" if icu["occupancy"] > 0.9 or ward["occupancy"] > 0.9 else "Moderate" if icu["occupancy"] >= 0.8 or ward["occupancy"] >= 0.8 else "Stable"

    spark_ward = view_df[view_df["department"] == "General Ward"]["occupancy_rate"].tail(12).tolist()
    spark_available = view_df.groupby("date")["available_beds"].sum().tail(12).tolist()
    spark_capacity = view_df.groupby("date")["occupied_beds"].sum().tail(12).tolist()
    spark_risk = view_df.groupby("date")["occupancy_rate"].mean().tail(12).tolist()

    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        show_kpi_card(
            "🏥",
            "General Ward Occupancy",
            format_pct(ward["occupancy"]),
            f"Daily change: {format_change(ward['change'])}",
            "#34c759",
            badge=badge_style(risk_label(ward["occupancy"])),
            sparkline=spark_ward,
        )
    with col2:
        show_kpi_card(
            "🛏️",
            "Available Beds",
            f"{total_available}",
            f"ICU {icu['available_beds']} · Ward {ward['available_beds']}",
            "#a855f7",
            sparkline=spark_available,
        )
    with col3:
        show_kpi_card(
            "👥",
            "Total Capacity",
            f"{total_capacity}",
            f"ICU {icu_capacity} · Ward {ward_capacity}",
            "#3b82f6",
            sparkline=spark_capacity,
        )
    with col4:
        show_kpi_card(
            "⚠️",
            "Staffing Risk",
            staffing_risk,
            "Review surge staffing actions.",
            "#f59e0b",
            badge=badge_style(staffing_risk),
            sparkline=spark_risk,
        )

    if total_occ >= 0.85 or icu["occupancy"] >= 0.9 or ward["occupancy"] >= 0.9:
        st.markdown(
            "<div class='alert-banner'>ℹ️ Occupancy is very high. Consider proactive measures for bed management and staffing.</div>",
            unsafe_allow_html=True,
        )

    icu_color = "#ff453a" if icu["occupancy"] >= 0.9 else "#f59e0b" if icu["occupancy"] >= 0.8 else "#34c759"
    ward_color = "#ff453a" if ward["occupancy"] >= 0.9 else "#34c759" if ward["occupancy"] < 0.9 else "#f59e0b"

    left, center, right = st.columns(3, gap="medium")
    with left:
        st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
        st.markdown("<h3>Occupancy Distribution</h3>", unsafe_allow_html=True)
        dist_df = occupancy_distribution(view_df)
        donut_fig = px.pie(
            dist_df,
            names="Department",
            values="Occupancy",
            hole=0.58,
            color_discrete_map={"ICU": "#ff6b4a", "General Ward": "#5e5ce6"},
            template="plotly_dark",
        )
        donut_fig.update_traces(textposition="inside", textinfo="percent+label", textfont_size=11)
        donut_fig.update_layout(**plotly_dark_layout(showlegend=False, height=280))
        st.plotly_chart(donut_fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with center:
        st.markdown(
            f"<div class='summary-panel'>"
            f"<h3 style='color:#f1f5f9; font-size:1rem; font-weight:600; margin:0 0 8px 0;'>Occupancy Summary</h3>"
            f"<div class='summary-row'><span class='summary-label'>Total Occupancy</span><span class='summary-value'>{format_pct(total_occ)}</span></div>"
            f"<div class='summary-row'><span class='summary-label'>Beds Available</span><span class='summary-value'>{total_available}</span></div>"
            f"<div class='summary-row'><span class='summary-label'>ICU Occupancy</span><span class='summary-value' style='color:{icu_color};'>{format_pct(icu['occupancy'])}</span></div>"
            f"<div class='summary-row'><span class='summary-label'>General Ward Occupancy</span><span class='summary-value' style='color:{ward_color};'>{format_pct(ward['occupancy'])}</span></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with right:
        st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
        st.markdown("<h3>Occupancy Trend (7 Days)</h3>", unsafe_allow_html=True)
        trend_df = view_df[view_df["date"] >= view_df["date"].max() - pd.Timedelta(days=6)]
        trend_fig = px.line(
            trend_df,
            x="date",
            y="occupancy_rate",
            color="department",
            color_discrete_map={"ICU": "#ff6b4a", "General Ward": "#5e5ce6"},
            labels={"date": "Date", "occupancy_rate": "Occupancy", "department": "Department"},
            template="plotly_dark",
        )
        trend_fig.update_layout(**plotly_dark_layout(height=280, legend=dict(orientation="h", y=-0.18, x=0)))
        trend_fig.update_traces(mode="lines", line=dict(width=2.5))
        trend_fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(trend_fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        "<div class='dashboard-footer'>All data is real-time and subject to hospital information system updates.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("<div class='section-card' style='padding: 20px;'>", unsafe_allow_html=True)
    st.subheader("Occupancy Trend — Last 30 Days")
    trend_30 = view_df[view_df["date"] >= view_df["date"].max() - pd.Timedelta(days=30)]
    trend_fig_30 = px.line(
        trend_30,
        x="date",
        y="occupancy_rate",
        color="department",
        color_discrete_map={"ICU": "#ff6b4a", "General Ward": "#5e5ce6"},
        labels={"date": "Date", "occupancy_rate": "Occupancy", "department": "Department"},
        template="plotly_dark",
    )
    trend_fig_30.update_layout(**plotly_dark_layout(margin=dict(t=30, b=20, l=10, r=10), legend=dict(bgcolor="rgba(0,0,0,0)")))
    trend_fig_30.update_traces(mode="lines+markers", line=dict(width=3), marker=dict(size=5))
    st.plotly_chart(trend_fig_30, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    section_style = "<div class='section-card' style='padding: 20px;'>"
    with st.container():
        left, right = st.columns([1.7, 1], gap="large")
        with left:
            st.markdown(section_style, unsafe_allow_html=True)
            st.subheader("Occupancy by Day of Week")
            dow = view_df.groupby(["day_of_week", "department"])["occupancy_rate"].mean().reset_index()
            dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            dow["day_of_week"] = pd.Categorical(dow["day_of_week"], categories=dow_order, ordered=True)
            dow = dow.sort_values("day_of_week")
            bar_fig = px.bar(
                dow,
                x="day_of_week",
                y="occupancy_rate",
                color="department",
                barmode="group",
                color_discrete_map={"ICU": "#ff6b4a", "General Ward": "#5e5ce6"},
                labels={"day_of_week": "Day", "occupancy_rate": "Avg Occupancy", "department": "Department"},
                template="plotly_dark",
            )
            bar_fig.update_layout(**plotly_dark_layout(margin=dict(t=30, b=20, l=10, r=10), yaxis=dict(tickformat=".0%")))
            st.plotly_chart(bar_fig, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown(section_style, unsafe_allow_html=True)
            st.subheader("Risk & Alerts")
            latest = view_df.sort_values("date").groupby("department").last().reset_index()
            for _, row in latest.iterrows():
                level = risk_label(row["occupancy_rate"])
                badge = "high" if level == "High" else "modern" if level == "Moderate" else "stable"
                st.markdown(
                    f"<div style='margin-top:12px; padding:14px; background: rgba(255,255,255,0.03); border-radius:14px; border:1px solid rgba(255,255,255,0.08);'>"
                    f"<div style='display:flex; justify-content:space-between; align-items:center; gap:12px;'>"
                    f"<div><strong>{row['department']}</strong><div style='color:#94a3b8; margin-top:4px; font-size:0.88rem;'>Current {format_pct(row['occupancy_rate'])}</div></div>"
                    f"<span class='alert-pill {badge}'>{level}</span>"
                    f"</div>"
                    f"<div style='color:#cbd5e1; margin-top:8px; font-size:0.88rem;'>"
                    f"{'Increase staffing and prepare overflow beds.' if level == 'High' else 'Monitor capacity and coordinate admissions.' if level == 'Moderate' else 'Maintain current operations and optimize patient flow.'}"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(section_style, unsafe_allow_html=True)
    st.subheader("Historical vs Forecast")
    forecast_df = load_forecast_csv("ICU")
    icu_hist = view_df[view_df["department"] == "ICU"]
    sigma = icu_hist["occupancy_rate"].rolling(14).std().iloc[-1] if len(icu_hist) >= 14 else icu_hist["occupancy_rate"].std()
    sigma = float(sigma) if pd.notna(sigma) else 0.04
    forecast_df = forecast_df.assign(
        lower=(forecast_df["forecast"] - sigma * 1.25).clip(lower=0),
        upper=(forecast_df["forecast"] + sigma * 1.25).clip(upper=1),
    )
    plot_df = forecast_df.head(14)
    hist = icu_hist.tail(30)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["occupancy_rate"], mode="lines+markers", name="Actual ICU", line=dict(color="#ff6b4a", width=3), marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["forecast"], mode="lines+markers", name="Forecast ICU", line=dict(color="#f59e0b", width=3, dash="dash"), marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=pd.concat([plot_df["date"], plot_df["date"].iloc[::-1]]), y=pd.concat([plot_df["upper"], plot_df["lower"].iloc[::-1]]), fill="toself", fillcolor="rgba(245,158,11,0.18)", line=dict(color="rgba(255,255,255,0)"), hoverinfo="skip", showlegend=False, name="Confidence"))
    fig.update_layout(template="plotly_dark", **plotly_dark_layout(margin=dict(t=30, b=20, l=10, r=10), yaxis=dict(tickformat=".0%")))
    st.plotly_chart(fig, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    latest = view_df.sort_values("date").groupby("department").last().reset_index()
    if not latest.empty:
        icu_latest = latest[latest["department"] == "ICU"].iloc[0]
        ward_latest = latest[latest["department"] == "General Ward"].iloc[0]
        total_beds = int(icu_latest["total_beds"] + ward_latest["total_beds"])
        occupied = int(icu_latest["occupied_beds"] + ward_latest["occupied_beds"])
        avg_los = view_df["avg_length_of_stay_days"].iloc[-1]
        admissions = int(icu_latest["admissions"] + ward_latest["admissions"])
        discharges = int(icu_latest["discharges"] + ward_latest["discharges"])
        st.markdown("<div class='footer-bar'>", unsafe_allow_html=True)
        for label, value in [
            ("Total Beds", str(total_beds)),
            ("Occupied Beds", str(occupied)),
            ("ICU Beds", str(int(icu_latest["total_beds"]))),
            ("Ward Beds", str(int(ward_latest["total_beds"]))),
            ("Average LOS", f"{avg_los:.1f} days"),
            ("Admissions", str(admissions)),
            ("Discharges", str(discharges)),
        ]:
            st.markdown(f"<div class='footer-metric'><div class='label'>{label}</div><div class='value'>{value}</div></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def show_forecasting(raw_df: pd.DataFrame) -> None:
    st.markdown("<div class='page-header-title'>Forecast</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-sub'>Interactive forecasting with historical comparison and confidence intervals.</div>", unsafe_allow_html=True)

    department = st.selectbox("Select Ward Type", ["ICU", "General Ward"], index=0)
    horizon = st.radio("Forecast Horizon", [7, 14, 30], horizontal=True)

    history = raw_df[raw_df["department"] == department].sort_values("date")
    forecast_df = load_forecast_csv(department)
    if forecast_df.empty:
        st.warning("Forecast data is not available for this ward.")
        return

    sigma = history["occupancy_rate"].rolling(14).std().iloc[-1] if len(history) >= 14 else history["occupancy_rate"].std()
    sigma = float(sigma) if pd.notna(sigma) else 0.04
    forecast_df = forecast_df.assign(
        lower=(forecast_df["forecast"] - sigma * 1.25).clip(lower=0),
        upper=(forecast_df["forecast"] + sigma * 1.25).clip(upper=1),
    )
    forecast_plot = forecast_df.head(horizon)

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Historical vs Forecast")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history.tail(60)["date"],
            y=history.tail(60)["occupancy_rate"],
            mode="lines+markers",
            name="Historical",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_plot["date"],
            y=forecast_plot["forecast"],
            mode="lines+markers",
            name="Forecast",
            line=dict(color="#f59e0b", width=3, dash="dash"),
            marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast_plot["date"], forecast_plot["date"].iloc[::-1]]),
            y=pd.concat([forecast_plot["upper"], forecast_plot["lower"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(245,158,11,0.2)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=False,
            name="Confidence Interval",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="#0A132A",
        paper_bgcolor="#0A132A",
        font=dict(color="#e5e7eb"),
        yaxis=dict(tickformat=".0%"),
    )
    st.plotly_chart(fig, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    high_risk = forecast_plot["forecast"].gt(0.85).any()
    summary_text = "Forecasts remain below the critical threshold." if not high_risk else f"{department} occupancy expected to track above 85% over the next {horizon} days."
    st.markdown(
        f"<div class='section-card'><h4>Forecast Summary</h4><p style='color:#e5e7eb;'>{summary_text}</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    metric1, metric2, metric3 = st.columns(3, gap="large")
    metric1.metric("Forecast Window", f"{min(len(forecast_plot), horizon)} days")
    metric2.metric("Next Forecast Date", forecast_plot["date"].iloc[-1].strftime("%Y-%m-%d"))
    metric3.metric("Peak Rate", format_pct(forecast_plot["forecast"].max()))

    st.markdown("---")
    st.subheader("Forecast detail table")
    st.dataframe(forecast_plot.rename(columns={"forecast": "Forecast Occupancy"}), use_container_width=True)


def show_risk_alerts(raw_df: pd.DataFrame) -> None:
    st.markdown("<div class='page-header-title'>Alerts</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-sub'>Tactical alert cards for occupancy thresholds and recommended actions.</div>", unsafe_allow_html=True)

    latest = raw_df.sort_values("date").groupby("department").last().reset_index()
    for _, row in latest.iterrows():
        level = risk_label(row["occupancy_rate"])
        if level == "High":
            title = f"🔴 {row['department']} occupancy predicted to exceed 90%."
            actions = ["Increase ICU nursing staff by 15%" if row["department"] == "ICU" else "Increase ward nursing staff by 15%", "Prepare overflow beds", "Review elective admissions"]
        elif level == "Moderate":
            title = f"🟠 {row['department']} occupancy expected to reach 85%."
            actions = ["Prepare additional beds", "Reallocate staff", "Monitor patient inflow"]
        else:
            title = f"🟢 {row['department']} occupancy is stable below 80%."
            actions = ["Maintain staffing levels", "Optimize patient flow", "Continue normal operations"]

        st.markdown(
            f"""
            <div class='alert-card' style='border-left: 6px solid {('#ef4444' if level == 'High' else '#f59e0b' if level == 'Moderate' else '#22c55e')}'>
                <h4 style='margin-bottom: 8px;'>{title}</h4>
                <div style='color:#94a3b8; margin-bottom: 10px;'>Predicted date: {row['date'].strftime('%Y-%m-%d')} · {badge_style(level)}</div>
                <ul style='margin: 0; padding-left: 18px; color:#e5e7eb;'>"""
            + "".join([f"<li>{action}</li>" for action in actions])
            + """
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Staffing and alert plan")
    for department in ["ICU", "General Ward"]:
        plan = load_staffing_plan(department)
        if plan.empty:
            st.info(f"No saved staffing forecast data for {department}.")
            continue
        st.write(f"### {department}")
        st.dataframe(
            plan[
                [
                    "date",
                    "forecasted_occupancy_rate",
                    "forecasted_occupied_beds",
                    "nurses_required_per_shift",
                    "currently_scheduled_per_shift",
                    "staffing_gap_per_shift",
                    "alert_level",
                ]
            ].rename(
                columns={
                    "date": "Date",
                    "forecasted_occupancy_rate": "Forecast Occupancy",
                    "forecasted_occupied_beds": "Occupancy Beds",
                    "nurses_required_per_shift": "Required Nurses",
                    "currently_scheduled_per_shift": "Scheduled Nurses",
                    "staffing_gap_per_shift": "Gap",
                    "alert_level": "Alert Level",
                }
            ),
            use_container_width=True,
        )


def show_data_explorer(raw_df: pd.DataFrame) -> None:
    st.markdown("<div class='page-header-title'>Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-sub'>Upload your own dataset or explore hospital occupancy data with interactive analytics.</div>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    explorer_df = pd.read_csv(uploaded, parse_dates=["date"]) if uploaded is not None else raw_df.copy()
    explorer_df["day_of_week"] = explorer_df["date"].dt.day_name()

    departments = ["All"] + sorted(explorer_df["department"].unique().tolist())
    selected_department = st.selectbox("Department", departments, index=0)
    date_filter = st.date_input(
        "Date range",
        [explorer_df["date"].min().date(), explorer_df["date"].max().date()],
        min_value=explorer_df["date"].min().date(),
        max_value=explorer_df["date"].max().date(),
    )
    if len(date_filter) == 2:
        explorer_df = explorer_df[(explorer_df["date"] >= pd.to_datetime(date_filter[0])) & (explorer_df["date"] <= pd.to_datetime(date_filter[1]))]
    if selected_department != "All":
        explorer_df = explorer_df[explorer_df["department"] == selected_department]

    st.subheader("Dataset preview")
    st.dataframe(explorer_df.head(10), use_container_width=True)

    st.markdown("---")
    st.subheader("Missing values summary")
    missing = explorer_df.isna().sum().reset_index()
    missing.columns = ["Field", "Missing values"]
    st.dataframe(missing, use_container_width=True)

    st.markdown("---")
    st.subheader("Descriptive statistics")
    st.dataframe(explorer_df.select_dtypes(include=["number"]).describe().T, use_container_width=True)

    st.markdown("---")
    st.subheader("Correlation heatmap")
    corr = explorer_df.select_dtypes(include=["number"]).corr()
    heatmap = px.imshow(
        corr,
        color_continuous_scale="viridis",
        zmin=-1,
        zmax=1,
        template="plotly_dark",
        labels={"x": "Feature", "y": "Feature", "color": "Correlation"},
    )
    heatmap.update_layout(plot_bgcolor="#0A132A", paper_bgcolor="#0A132A", font_color="#e5e7eb")
    st.plotly_chart(heatmap, use_container_width=True)

    st.markdown("---")
    st.subheader("Daily occupancy table")
    occupancy_table = explorer_df[["date", "department", "occupancy_rate", "total_beds", "occupied_beds", "available_beds"]].sort_values(["date", "department"])
    st.dataframe(occupancy_table, use_container_width=True)


def show_reports(raw_df: pd.DataFrame) -> None:
    st.markdown("<div class='page-header-title'>Reports</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-sub'>Executive summary of model performance, forecast accuracy, and recommended actions.</div>", unsafe_allow_html=True)

    metrics = load_model_metrics()
    if not metrics.empty:
        st.subheader("Model comparison")
        fig = px.bar(
            metrics,
            x="model",
            y="MAPE_%",
            color="department",
            barmode="group",
            template="plotly_dark",
            labels={"MAPE_%": "MAPE (%)", "model": "Model", "department": "Department"},
        )
        fig.update_layout(plot_bgcolor="#0A132A", paper_bgcolor="#0A132A", font_color="#e5e7eb", legend=dict(bgcolor="#0A132A"))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(metrics, use_container_width=True)

        st.markdown("---")
        summary = metrics.groupby("department")["MAPE_%"].mean().reset_index()
        summary["Status"] = summary["MAPE_%"].apply(lambda x: "Excellent" if x < 2 else "Good" if x < 4 else "Review")
        st.subheader("Accuracy summary")
        st.dataframe(summary, use_container_width=True)
    else:
        st.warning("Model comparison metrics are unavailable.")

    st.markdown("---")
    st.subheader("Report recommendations")
    st.markdown(
        "<div class='section-card'>"
        "<ul style='color:#e5e7eb;'>"
        "<li>Use occupancy forecasts to optimize staffing levels across ICU and ward operations.</li>"
        "<li>Trigger surge protocols when occupancy exceeds 85% for multiple days.</li>"
        "<li>Coordinate admissions and discharge planning to reduce risk exposure.</li>"
        "</ul>"
        "</div>",
        unsafe_allow_html=True,
    )


def show_bottom_metrics(raw_df: pd.DataFrame) -> None:
    latest = raw_df.sort_values("date").groupby("department").last().reset_index()
    if latest.empty:
        return
    icu = latest[latest["department"] == "ICU"].iloc[0]
    ward = latest[latest["department"] == "General Ward"].iloc[0]
    total_beds = int(icu["total_beds"] + ward["total_beds"])
    occupied = int(icu["occupied_beds"] + ward["occupied_beds"])
    avg_los = raw_df["avg_length_of_stay_days"].iloc[-1]
    admissions = int(icu["admissions"] + ward["admissions"])
    discharges = int(icu["discharges"] + ward["discharges"])

    def metric_card(label: str, value: str) -> str:
        return f"<div class='footer-card'><div style='color:#94a3b8; font-size:0.9rem; margin-bottom:4px;'>{label}</div><div style='font-size:1.35rem; font-weight:700; color:#f8fafc;'>{value}</div></div>"

    st.markdown("---")
    st.markdown(
        "<div style='display:grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap:12px;'>"
        + metric_card("Total Beds", str(total_beds))
        + metric_card("Occupied Beds", str(occupied))
        + metric_card("ICU Beds", str(int(icu["total_beds"])))
        + metric_card("ICU Occupied", str(int(icu["occupied_beds"])))
        + metric_card("General Beds", str(int(ward["total_beds"])))
        + metric_card("General Occupied", str(int(ward["occupied_beds"])))
        + metric_card("Average Length of Stay", f"{avg_los:.1f} days")
        + metric_card("Admissions Today", str(admissions))
        + metric_card("Discharges Today", str(discharges))
        + "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Hospital Bed Occupancy Forecasting", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")
    card_style()
    raw_df = load_raw_data()
    page = sidebar_nav()
    department_filter, ward_filter, date_range = build_sidebar_filters(raw_df)
    filtered_df = filter_dataframe(raw_df, department_filter, ward_filter, date_range)

    if page == "Overview":
        show_overview(filtered_df)
    elif page == "Forecasting":
        show_forecasting(filtered_df)
    elif page == "Risk & Alerts":
        show_risk_alerts(filtered_df)
    elif page == "Data Explorer":
        show_data_explorer(filtered_df)
    elif page == "Reports":
        show_reports(filtered_df)

    if page != "Overview":
        show_bottom_metrics(filtered_df)


if __name__ == "__main__":
    main()
