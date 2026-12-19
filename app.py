"""Streamlit app for the Diabetes Prediction project.   Run:  streamlit run app.py"""
import io, json, os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

import diabetes_utils as du

st.set_page_config(page_title="Diabetes Prediction & Data Explorer", layout="wide")
DEFAULT_CSV = "data/Diabetes-NHANESDataset.csv"
OUT = "outputs"
DISCLAIMER = "Educational use only - this is a machine-learning demo, NOT a medical diagnosis."


# helpers
@st.cache_data(show_spinner=False)
def load_default():
    return pd.read_csv(DEFAULT_CSV)


def load_uploaded(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")


@st.cache_resource(show_spinner=False)
def load_model():
    if not (os.path.exists(f"{OUT}/best_model.joblib") and os.path.exists(f"{OUT}/model_meta.json")):
        return None, None
    return joblib.load(f"{OUT}/best_model.joblib"), json.load(open(f"{OUT}/model_meta.json"))


def fig_download(fig, name):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    st.download_button("Download chart (PNG)", buf.getvalue(), file_name=name, mime="image/png")


def predict_frame(model, meta, frame):
    cols = meta["feature_cols"]
    X = frame.reindex(columns=cols)
    out = pd.DataFrame(index=frame.index)
    out["prediction"] = model.predict(X)
    if hasattr(model, "predict_proba"):
        out["probability_diabetic"] = model.predict_proba(X)[:, 1].round(3)
    return out


# sidebar / data source
st.sidebar.title("Diabetes ML Project")
page = st.sidebar.radio("Section", ["Dashboard", "Data Explorer", "Data Quality & Cleaning", "Visualization",
                                    "Machine Learning & Prediction", "Export"])
up = st.sidebar.file_uploader("Upload your own dataset (CSV / Excel)", type=["csv", "xlsx", "xls"])
try:
    if up is not None:
        data, source = load_uploaded(up), f"uploaded file: {up.name}"
    elif os.path.exists(DEFAULT_CSV):
        data, source = load_default(), "default NHANES diabetes dataset"
    else:
        st.error(f"Default dataset not found at {DEFAULT_CSV}. Please upload a file.")
        st.stop()
except Exception as e:                             
    st.error(f"Could not read the file: {e}")
    st.stop()
st.sidebar.caption(f"Using the {source}")


if "cleaned" not in st.session_state or st.session_state.get("source") != source:
    st.session_state["cleaned"], st.session_state["source"] = data.copy(), source
cleaned = st.session_state["cleaned"]
num_cols = cleaned.select_dtypes(include="number").columns.tolist()
cat_cols = cleaned.select_dtypes(exclude="number").columns.tolist()

# pages
if page == "Dashboard":
    st.title("Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(cleaned):,}")
    c2.metric("Columns", cleaned.shape[1])
    c3.metric("Missing cells", f"{int(cleaned.isna().sum().sum()):,}")
    c4.metric("Duplicate rows", int(cleaned.duplicated().sum()))
    ok, msgs = du.check_structure(cleaned)
    (st.success if ok else st.warning)(" ".join(msgs))
    if ok:
        st.metric("Target = 1 share", f"{100 * cleaned[du.TARGET].mean():.1f}%")
    st.info("Note: the definition of `Target` is not documented in the files supplied with the project; it is never modified here.")

elif page == "Data Explorer":
    st.title("Data Explorer")
    st.write(f"**Shape:** {cleaned.shape[0]:,} rows x {cleaned.shape[1]} columns  |  numeric: {len(num_cols)}  |  non-numeric: {len(cat_cols)}")
    st.subheader("First 10 rows"); st.dataframe(cleaned.head(10))
    st.subheader("Last 10 rows"); st.dataframe(cleaned.tail(10))
    st.subheader("Column types"); st.dataframe(cleaned.dtypes.astype(str).rename("dtype").to_frame())
    st.subheader("Descriptive statistics")
    if num_cols:
        st.dataframe(cleaned[num_cols].describe().T)
    if cat_cols:
        st.dataframe(cleaned[cat_cols].describe().T)

elif page == "Data Quality & Cleaning":
    st.title("Data Quality Report & Cleaning")
    rep = du.data_quality_report(cleaned, verbose=False)
    st.subheader("Detected issues")
    for i in rep["issues"]:
        st.write("- " + i)
    st.subheader("Missing values"); st.dataframe(rep["missing"])
    st.subheader("Potential outliers (IQR rule)"); st.dataframe(rep["outliers"])
    st.subheader("Apply cleaning operations")
    with st.form("clean"):
        drop_dup = st.checkbox("Drop exact duplicate rows", value=False)
        thr = st.slider("Drop columns with missing % >=", 10, 100, 100, help="100 = keep all columns")
        impute = st.selectbox("Fill missing values (for exploration)", ["Do nothing", "Median (numeric) / mode (text)"])
        cap = st.checkbox("Cap numeric outliers with the IQR rule", value=False)
        go = st.form_submit_button("Apply")
    if go:
        df2 = cleaned.copy()
        if drop_dup:
            df2 = df2.drop_duplicates()
        if thr < 100:
            df2 = df2.loc[:, df2.isna().mean() * 100 < thr]
        protected = [c for c in du.ID_COLS + [du.TARGET] if c in df2.columns]
        work = [c for c in df2.select_dtypes(include="number").columns if c not in protected]
        if cap and work:
            df2[work] = du.IQRCapper().fit_transform(df2[work])
        if impute != "Do nothing":
            for c in df2.columns:
                if c in protected:
                    continue                            
                if df2[c].dtype.kind in "if":
                    df2[c] = df2[c].fillna(df2[c].median())
                else:
                    m = df2[c].mode()
                    if len(m):
                        df2[c] = df2[c].fillna(m.iloc[0])
        st.session_state["cleaned"] = df2
        st.success(f"Cleaning applied: {cleaned.shape} -> {df2.shape}. (Identifier and Target columns are never altered.)")
    st.caption("This interactive cleaning is for exploration/export. The ML pipeline in the notebook does its own leakage-safe preprocessing inside Pipelines.")

elif page == "Visualization":
    st.title("Visualization")
    kind = st.selectbox("Chart type", ["Histogram", "Box plot", "Count / bar plot", "Pie chart", "Scatter plot", "Correlation heatmap"])
    hue = st.selectbox("Colour by (optional)", ["None"] + [c for c in cleaned.columns if cleaned[c].nunique() <= 10])
    hue = None if hue == "None" else hue
    fig, ax = plt.subplots(figsize=(9, 5))
    try:
        if kind == "Histogram":
            c = st.selectbox("Numeric column", num_cols)
            sns.histplot(data=cleaned, x=c, hue=hue, kde=True, ax=ax); ax.set_title(f"Distribution of {c}")
        elif kind == "Box plot":
            c = st.selectbox("Numeric column", num_cols)
            sns.boxplot(data=cleaned, x=hue, y=c, ax=ax); ax.set_title(f"{c}" + (f" by {hue}" if hue else ""))
        elif kind == "Count / bar plot":
            c = st.selectbox("Column", [x for x in cleaned.columns if cleaned[x].nunique() <= 30] or cleaned.columns)
            sns.countplot(data=cleaned, x=c, hue=hue, ax=ax); ax.set_title(f"Count of {c}")
        elif kind == "Pie chart":
            c = st.selectbox("Column", [x for x in cleaned.columns if cleaned[x].nunique() <= 10] or cleaned.columns)
            cleaned[c].value_counts().plot.pie(autopct="%1.1f%%", ax=ax); ax.set_ylabel(""); ax.set_title(c)
        elif kind == "Scatter plot":
            x = st.selectbox("X", num_cols, index=0); y = st.selectbox("Y", num_cols, index=min(1, len(num_cols) - 1))
            sns.scatterplot(data=cleaned.sample(min(5000, len(cleaned)), random_state=42), x=x, y=y, hue=hue, alpha=0.5, ax=ax)
            ax.set_title(f"{y} vs {x}")
        else:
            cols = st.multiselect("Columns", num_cols, default=num_cols[:12])
            if len(cols) >= 2:
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(cleaned[cols].corr(), annot=len(cols) <= 15, cmap="coolwarm", fmt=".2f", ax=ax)
                ax.set_title("Correlation heatmap")
        st.pyplot(fig); fig_download(fig, "chart.png")
    except Exception as e:
        st.warning(f"Could not draw this chart: {e}")

elif page == "Machine Learning & Prediction":
    st.title("Machine Learning & Prediction")
    ok, msgs = du.check_structure(cleaned)
    if not ok:
        st.error("The diabetes-specific model needs a binary 'Target' column and an 'SEQN' identifier. " + " ".join(msgs))
        st.info("General exploration, quality report, cleaning, visualization and export still work for this dataset.")
        st.stop()
    model, meta = load_model()
    if model is None:
        st.error("No trained model found. Run the notebook first (it creates outputs/best_model.joblib).")
        st.stop()
    t1, t2, t3 = st.tabs(["Model results", "Predict one patient", "Predict from file"])
    with t1:
        st.write(f"**Selected model:** {meta['model_name']}")
        if os.path.exists(f"{OUT}/model_comparison.csv"):
            st.dataframe(pd.read_csv(f"{OUT}/model_comparison.csv"))
        if os.path.exists(f"{OUT}/subgroup_evaluation.csv"):
            st.write("Performance by availability of laboratory values (realism check):")
            st.dataframe(pd.read_csv(f"{OUT}/subgroup_evaluation.csv"))
        for f, cap_ in [("roc_curves.png", "ROC curves"), ("confusion_matrices.png", "Confusion matrices"), ("feature_importance.png", "Feature importance")]:
            if os.path.exists(f"{OUT}/figures/{f}"):
                st.image(f"{OUT}/figures/{f}", caption=cap_)
        st.warning("Excluded from the models: SEQN, SEQN_new, SDDSRVYR, LBXGLU, LBXGLUSI, LBXSGL. The headline score is optimistic; see the realism table above.")
    with t2:
        st.info(DISCLAIMER)
        st.caption("Fields are pre-filled with typical (median) training values. Change what you know; leave a field empty if unknown.")
        key = meta["key_features"]; other = [c for c in meta["feature_cols"] if c not in key]
        vals = {}
        cols = st.columns(3)
        for i, c in enumerate(key):
            vals[c] = cols[i % 3].text_input(c, value=f"{meta['medians'][c]:.2f}", key=f"in_{c}")
        with st.expander("More (optional) measurements"):
            cols2 = st.columns(3)
            for i, c in enumerate(other):
                vals[c] = cols2[i % 3].text_input(c, value=f"{meta['medians'][c]:.2f}", key=f"in_{c}")
        if st.button("Predict"):
            parsed = {c: (None if v.strip() == "" else v) for c, v in vals.items()}
            clean, errors = du.validate_inputs(parsed, {k: tuple(v) for k, v in meta["ranges"].items()})
            if errors:
                for e in errors:
                    st.error(e)
            else:
                row = pd.DataFrame([{c: clean.get(c, np.nan) for c in meta["feature_cols"]}])
                res = predict_frame(model, meta, row).iloc[0]
                entered = int(row.notna().sum(axis=1).iloc[0])
                label = "Diabetic (Target = 1)" if res["prediction"] == 1 else "Non-diabetic (Target = 0)"
                (st.error if res["prediction"] == 1 else st.success)(f"Prediction: {label}")
                if "probability_diabetic" in res:
                    st.metric("Probability of Target = 1", f"{100 * res['probability_diabetic']:.1f}%")
                if entered < 0.7 * len(meta["feature_cols"]):
                    st.warning("Fewer than 70% of the inputs were provided. In this dataset, records with many missing laboratory values are mostly labelled diabetic, so predictions from sparse input can be unreliable.")
                st.caption(DISCLAIMER)
    with t3:
        st.info(DISCLAIMER)
        f = st.file_uploader("CSV/Excel with patient rows (identifier and glucose columns are ignored)", type=["csv", "xlsx"], key="batch")
        if f is not None:
            try:
                frame = load_uploaded(f)
                ignored = [c for c in frame.columns if c in du.MODEL_FEATURE_BLACKLIST]
                if ignored:
                    st.warning(f"Ignored (not allowed as inputs): {ignored}")
                known = [c for c in frame.columns if c in meta["feature_cols"]]
                if not known:
                    st.error("None of the model's input columns were found in the file.")
                else:
                    res = predict_frame(model, meta, frame[known])
                    st.dataframe(pd.concat([frame[known].reset_index(drop=True), res.reset_index(drop=True)], axis=1).head(200))
                    st.download_button("Download predictions (CSV)", res.to_csv(index=False), "predictions.csv")
            except Exception as e:
                st.error(f"Could not process the file: {e}")

else:  # Export
    st.title("Export & Download")
    st.download_button("Cleaned dataset (CSV)", cleaned.to_csv(index=False), "cleaned_dataset.csv", mime="text/csv")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        cleaned.head(50000).to_excel(xw, sheet_name="data", index=False)
        rep = du.data_quality_report(cleaned, verbose=False)
        rep["missing"].to_excel(xw, sheet_name="missing")
        rep["outliers"].to_excel(xw, sheet_name="outliers")
    st.download_button("Cleaned dataset + quality report (Excel)", buf.getvalue(), "cleaned_dataset.xlsx")
    st.subheader("PDF reports")
    if st.button("Generate data-quality PDF for the current dataset"):
        rep = du.data_quality_report(cleaned, verbose=False)
        secs = [{"heading": "Dataset overview", "paragraphs": [f"Source: {source}. {rep['dimensions']['rows']:,} rows x {rep['dimensions']['columns']} columns. Duplicate rows: {rep['duplicate_rows']}."]},
                {"heading": "Detected issues", "paragraphs": rep["issues"]},
                {"heading": "Highest missing-value percentages", "table": rep["missing"].head(15).reset_index().rename(columns={"index": "column"})},
                {"heading": "Highest outlier percentages (IQR)", "table": rep["outliers"].head(15).reset_index()}]
        os.makedirs(OUT, exist_ok=True)
        path = du.build_pdf_report(f"{OUT}/data_quality_report.pdf", secs, title="Data Quality Report")
        st.session_state["dq_pdf"] = open(path, "rb").read()
    if "dq_pdf" in st.session_state:
        st.download_button("Download data-quality PDF", st.session_state["dq_pdf"], "data_quality_report.pdf", mime="application/pdf")
    if os.path.exists(f"{OUT}/Diabetes_Project_Report.pdf"):
        st.download_button("Download full project report (generated by the notebook)", open(f"{OUT}/Diabetes_Project_Report.pdf", "rb").read(),
                           "Diabetes_Project_Report.pdf", mime="application/pdf")
    if os.path.exists(f"{OUT}/best_model.joblib"):
        st.download_button("Download trained model (joblib)", open(f"{OUT}/best_model.joblib", "rb").read(), "best_model.joblib")
    if os.path.exists(f"{OUT}/model_comparison.csv"):
        st.download_button("Download model evaluation results (CSV)", open(f"{OUT}/model_comparison.csv", "rb").read(), "model_comparison.csv")
