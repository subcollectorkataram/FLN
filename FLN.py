import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(page_title="District FLN Monitoring", layout="wide")
st.title("📊 District FLN Monitoring – FLN Analytics Dashboard (Plotly)")

# -----------------------------
# Config
# -----------------------------
SKILL_GROUPS = {
    "Telugu": ["Tel_ORF", "Tel_RC", "Tel_Writing"],
    "English": ["Eng_ORF", "Eng_RC", "Eng_Writing"],
    "Maths": ["Mat_Addition", "Mat_Subtraction", "Mat_Multiplication", "Mat_Division"],
}
ALL_SKILL_COLS = [c for group in SKILL_GROUPS.values() for c in group]

SUBJECT_COLORS = {
    "Telugu": "#2ca02c",
    "English": "#ff7f0e",
    "Maths": "#1f77b4",
}

# -----------------------------
# Helpers
# -----------------------------
def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.replace("\u00a0", " ", regex=True)
        .str.strip()
    )
    return df

def ensure_numeric(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def available_skills(df: pd.DataFrame) -> list:
    return [c for c in ALL_SKILL_COLS if c in df.columns]

def compute_mandal_skill_pct(df: pd.DataFrame, skills: list) -> pd.DataFrame:
    if "Mandal" not in df.columns:
        return pd.DataFrame()
    agg = (
        df.groupby("Mandal")[skills]
        .apply(lambda x: (x.sum() / x.count()) * 100)
        .reset_index()
    )
    return agg

def long_format(df: pd.DataFrame, id_col: str, value_cols: list, var="Skill", val="Percentage"):
    return df.melt(id_vars=id_col, value_vars=value_cols, var_name=var, value_name=val)

def subject_student_percent(df_students: pd.DataFrame, subject: str) -> float:
    skills = [s for s in SKILL_GROUPS[subject] if s in df_students.columns]
    if not skills:
        return np.nan
    subj_student_mean = df_students[skills].mean(axis=1, skipna=True)
    return float(subj_student_mean.mean(skipna=True) * 100)

def get_top_bottom_mandals(mandal_pct: pd.DataFrame, skills: list, k=5):
    if mandal_pct.empty:
        return pd.DataFrame(), pd.DataFrame()
    tmp = mandal_pct.copy()
    tmp["Overall %"] = tmp[skills].mean(axis=1)
    top5 = tmp.sort_values("Overall %", ascending=False).head(k)
    bottom5 = tmp.sort_values("Overall %", ascending=True).head(k)
    return top5[["Mandal", "Overall %"]], bottom5[["Mandal", "Overall %"]]

def find_sheet_for_class(sheets: dict, cls: str):
    if cls in sheets:
        return cls
    for key in sheets.keys():
        key_clean = key.strip().lower()
        if key_clean.startswith(cls.lower()):
            return key
        if key_clean.endswith(cls.lower()):
            return key
        if cls in key_clean:
            return key
    return None

def regression_scatter(df: pd.DataFrame, x_col: str, y_col: str, title: str):
    try:
        fig = px.scatter(
            df, x=x_col, y=y_col, opacity=0.6,
            trendline="ols", trendline_color_override="red",
            title=title
        )
    except Exception:
        fig = px.scatter(
            df, x=x_col, y=y_col, opacity=0.6, title=title
        )
    return fig

def pareto_weak_skills(df_students: pd.DataFrame, skills: list, top_n=8):
    if not skills:
        return go.Figure()
    prof = (df_students[skills].mean(skipna=True) * 100).sort_values()
    prof = prof.head(min(top_n, len(prof)))
    fig = px.bar(
        x=prof.index, y=prof.values,
        labels={"x": "Skill", "y": "Proficiency (%)"},
        title="🧩 Weakest Skills (Lowest Proficiency)"
    )
    fig.update_layout(xaxis_tickangle=-30)
    return fig

def subject_grouped_bar(mandal_pct: pd.DataFrame, subject: str):
    skills = [s for s in SKILL_GROUPS[subject] if s in mandal_pct.columns]
    if not skills or mandal_pct.empty:
        return go.Figure()
    df_long = mandal_pct.melt(id_vars="Mandal", value_vars=skills, var_name="Skill", value_name="Percentage")
    color_scales = {
        "Telugu": ["#a1d99b", "#41ab5d", "#006d2c"],
        "English": ["#fdbe85", "#fd8d3c", "#d94701"],
        "Maths": ["#9ecae1", "#4292c6", "#084594"],
    }
    colors = color_scales.get(subject, [SUBJECT_COLORS.get(subject, "#636EFA")] * len(skills))
    color_map = {skill: color for skill, color in zip(skills, colors)}
    fig = px.bar(
        df_long,
        x="Mandal",
        y="Percentage",
        color="Skill",
        barmode="group",
        title=f"{subject} – Mandal-wise Proficiency",
        color_discrete_map=color_map
    )
    fig.update_layout(xaxis_tickangle=-30, legend_title_text="Skill")
    return fig

def subject_boxplots(df_aggregated: pd.DataFrame, subject: str, group_by_col: str):
    skills = [s for s in SKILL_GROUPS[subject] if s in df_aggregated.columns]
    if not skills:
        return go.Figure()
    df_long = df_aggregated.melt(id_vars=group_by_col, value_vars=skills, var_name="Skill", value_name="Avg_Score")
    fig = px.box(
        df_long,
        x="Skill",
        y="Avg_Score",
        points="all",
        title=f"📦 {subject} – Distribution of Avg Scores (by {group_by_col})"
    )
    fig.update_layout(xaxis_tickangle=-30)
    return fig

def render_tab(df_raw: pd.DataFrame, label: str):
    df = clean_columns(df_raw)
    skills = available_skills(df)

    if "Mandal" not in df.columns:
        st.error(f"'{label}' data has no 'Mandal' column.")
        return

    df_students = df.copy()
    df_students = ensure_numeric(df_students, skills)

    # ---- KPIs ----
    col1, col2, col3, col4 = st.columns(4)
    total_students = int(len(df_students))
    tel_avg = subject_student_percent(df_students, "Telugu")
    eng_avg = subject_student_percent(df_students, "English")
    math_avg = subject_student_percent(df_students, "Maths")

    with col1:
        st.metric("👥 Students", f"{total_students:,}")
    with col2:
        st.metric("🟩 Telugu Avg %", f"{tel_avg:.1f}" if not np.isnan(tel_avg) else "NA")
    with col3:
        st.metric("🟧 English Avg %", f"{eng_avg:.1f}" if not np.isnan(eng_avg) else "NA")
    with col4:
        st.metric("🟦 Maths Avg %", f"{math_avg:.1f}" if not np.isnan(math_avg) else "NA")

    # ---- Tables: Lowest Performing Schools ----
    st.subheader("📚 School Performance Insights")
    if "School Code" in df.columns and "Mandal" in df.columns:
        
        df_schools = df_students.copy()
        df_schools['Overall_Score'] = df_schools[skills].mean(axis=1, skipna=True)
        
        school_performance = df_schools.groupby(['Mandal', 'School Code', 'School Name']).agg(
            Avg_Overall_Score=('Overall_Score', 'mean'),
            Student_Count=('Unique Id', 'count')
        ).reset_index()
        
        school_performance = school_performance.sort_values(by='Avg_Overall_Score', ascending=True)
        school_performance['Avg_Overall_Score'] = school_performance['Avg_Overall_Score'] * 100
        
        st.subheader("🔻 5 Lowest Performing Schools")
        st.dataframe(school_performance.head(5), use_container_width=True)

       # median_student_count = school_performance['Student_Count'].median()
        median_student_count = 50
        st.subheader(f"🔻 5 Lowest Performing Schools (Strength > Median: {int(median_student_count)})")
        
        large_schools = school_performance[school_performance['Student_Count'] > median_student_count].sort_values(by='Avg_Overall_Score', ascending=True)
        st.dataframe(large_schools.head(5), use_container_width=True)

    else:
        st.info("School-level analysis unavailable (missing 'School Code' or 'Mandal' column).")

    # ---- Visualizations ----
    mandal_pct = compute_mandal_skill_pct(df_students, skills)
    top5, bottom5 = get_top_bottom_mandals(mandal_pct, skills)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🏆 Top 5 Mandals (Overall %)")
        st.dataframe(top5.reset_index(drop=True), use_container_width=True)
    with c2:
        st.subheader("🔻 Bottom 5 Mandals (Overall %)")
        st.dataframe(bottom5.reset_index(drop=True), use_container_width=True)
    with st.expander("📋 Mandal-wise Skill Percentages (Table)", expanded=False):
        st.dataframe(mandal_pct, use_container_width=True)

    st.subheader("📊 Subject-wise Grouped Bars (Mandal Comparison)")
    cA, cB, cC = st.columns(3)
    with cA: st.plotly_chart(subject_grouped_bar(mandal_pct, "Telugu"), use_container_width=True, theme="streamlit")
    with cB: st.plotly_chart(subject_grouped_bar(mandal_pct, "English"), use_container_width=True, theme="streamlit")
    with cC: st.plotly_chart(subject_grouped_bar(mandal_pct, "Maths"), use_container_width=True, theme="streamlit")

    st.subheader("📦 School/Mandal-level Distribution (Boxplots)")
    group_by_col = "Mandal"
    df_aggregated = mandal_pct
    if "School Code" in df.columns:
        group_by_col = "School Code"
        df_aggregated = df.groupby(group_by_col)[skills].mean().reset_index()
    d1, d2, d3 = st.columns(3)
    with d1: st.plotly_chart(subject_boxplots(df_aggregated, "Telugu", group_by_col), use_container_width=True, theme="streamlit")
    with d2: st.plotly_chart(subject_boxplots(df_aggregated, "English", group_by_col), use_container_width=True, theme="streamlit")
    with d3: st.plotly_chart(subject_boxplots(df_aggregated, "Maths", group_by_col), use_container_width=True, theme="streamlit")

    st.subheader("🧭 Weakest Skills (Pareto)")
    st.plotly_chart(pareto_weak_skills(df_students, skills, top_n=8), use_container_width=True, theme="streamlit")

    st.subheader("📈 Relationships (Regression)")
    df_subject_avgs = pd.DataFrame()
    if "School Code" in df.columns:
        df_subject_avgs = df_students.groupby("School Code").apply(
            lambda x: pd.Series({
                'Telugu Avg': x[[s for s in SKILL_GROUPS['Telugu'] if s in x.columns]].mean(axis=1).mean(),
                'English Avg': x[[s for s in SKILL_GROUPS['English'] if s in x.columns]].mean(axis=1).mean(),
                'Maths Avg': x[[s for s in SKILL_GROUPS['Maths'] if s in x.columns]].mean(axis=1).mean()
            })
        ).reset_index()
    elif "Mandal" in df.columns:
        df_subject_avgs = df_students.groupby("Mandal").apply(
            lambda x: pd.Series({
                'Telugu Avg': x[[s for s in SKILL_GROUPS['Telugu'] if s in x.columns]].mean(axis=1).mean(),
                'English Avg': x[[s for s in SKILL_GROUPS['English'] if s in x.columns]].mean(axis=1).mean(),
                'Maths Avg': x[[s for s in SKILL_GROUPS['Maths'] if s in x.columns]].mean(axis=1).mean()
            })
        ).reset_index()
    if not df_subject_avgs.empty:
        reg_pairs = [("English Avg", "Telugu Avg", "English vs Telugu (School/Mandal Averages)"),
                     ("Telugu Avg", "Maths Avg", "Telugu vs Maths (School/Mandal Averages)"),
                     ("English Avg", "Maths Avg", "English vs Maths (School/Mandal Averages)")]
        r1, r2, r3 = st.columns(3)
        for (x_col, y_col, title), holder in zip(reg_pairs, (r1, r2, r3)):
            if x_col in df_subject_avgs.columns and y_col in df_subject_avgs.columns:
                with holder:
                    fig = regression_scatter(df_subject_avgs, x_col, y_col, title)
                    st.plotly_chart(fig, use_container_width=True, theme="streamlit")
            else:
                with holder: st.info("Missing subject average data for this chart.")
    else: st.info("Regression charts unavailable.")

# -----------------------------
# App – File input & Tabs
# -----------------------------
st.sidebar.header("⚙️ Settings")
uploaded = st.sidebar.file_uploader("Upload FLN Excel File", type=["xlsx"])
if not uploaded:
    st.info("📂 Please upload the FLN Excel (.xlsx) file to begin.")
else:
    sheets = pd.read_excel(uploaded, sheet_name=None, engine="openpyxl")
    tab_labels = ["All", "2", "3", "4", "5"]
    tabs = st.tabs(tab_labels)
    sheet_map = {cls: find_sheet_for_class(sheets, cls) for cls in ["2", "3", "4", "5"]}
    with tabs[0]:
        st.header("All Classes – District View")
        valid_frames = [sheets[sname] for cls, sname in sheet_map.items() if sname and sname in sheets]
        if not valid_frames: valid_frames = list(sheets.values())
        all_df = pd.concat(valid_frames, ignore_index=True)
        render_tab(all_df, "All Classes")
        st.subheader("📈 Progression Across Classes (Subject Averages)")
        prog_rows = []
        for cls in ["2", "3", "4", "5"]:
            sname = sheet_map.get(cls)
            if not sname: continue
            df_cls = clean_columns(sheets[sname])
            skills_cls = available_skills(df_cls)
            if not skills_cls: continue
            df_cls = ensure_numeric(df_cls, skills_cls)
            row = {"Class": cls}
            for subj in SKILL_GROUPS:
                row[subj] = subject_student_percent(df_cls, subj)
            prog_rows.append(row)
        if prog_rows:
            prog_df = pd.DataFrame(prog_rows).sort_values("Class")
            prog_long = prog_df.melt(id_vars="Class", value_vars=list(SUBJECT_COLORS.keys()),
                                     var_name="Subject", value_name="Percentage")
            fig_prog = px.line(prog_long, x="Class", y="Percentage", color="Subject",
                               markers=True, title="Average Subject Proficiency by Class (2→5)",
                               color_discrete_map=SUBJECT_COLORS)
            st.plotly_chart(fig_prog, use_container_width=True, theme="streamlit")
        else: st.info("Progression chart unavailable.")
    for i, cls in enumerate(["2", "3", "4", "5"], start=1):
        with tabs[i]:
            sname = sheet_map.get(cls)
            if sname and sname in sheets:
                st.header(f"Class {cls} – Mandal View")
                render_tab(sheets[sname], f"Class {cls}")
            else: st.warning(f"Sheet for Class {cls} not found. Available sheets: {list(sheets.keys())}")