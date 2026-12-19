import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET = "Target"
ID_COLS = ["SEQN", "SEQN_new"]                      
GLUCOSE_COLS = ["LBXGLU", "LBXGLUSI", "LBXSGL"]      
SURVEY_COL = "SDDSRVYR"                              
MODEL_FEATURE_BLACKLIST = [TARGET] + ID_COLS + GLUCOSE_COLS + [SURVEY_COL]



def check_structure(df, target=TARGET, group_col="SEQN"):
    msgs, ok = [], True
    if target not in df.columns:
        ok = False
        msgs.append(f"Missing required target column '{target}'.")
    else:
        values = set(pd.Series(df[target]).dropna().unique())
        if not values.issubset({0, 1}):
            ok = False
            msgs.append(f"Target must be binary (0/1) but contains: {sorted(values)[:10]}")
        if df[target].isna().any():
            ok = False
            msgs.append("Target contains missing values.")
    if group_col not in df.columns:
        ok = False
        msgs.append(f"Missing identifier column '{group_col}' (needed for group-aware splitting).")
    if ok:
        msgs.append("Structure OK: binary Target and SEQN identifier found.")
    return ok, msgs



# 1. Automatic data quality report 

def data_quality_report(df, iqr_factor=1.5, verbose=True):
    """Build a data quality report for ANY DataFrame. Returns a dict of tables/values."""
    report = {}
    n_rows, n_cols = df.shape
    report["dimensions"] = {"rows": n_rows, "columns": n_cols}

    miss = df.isna().sum()
    report["missing"] = pd.DataFrame({
        "missing_count": miss,
        "missing_pct": (miss / max(n_rows, 1) * 100).round(2),
    }).sort_values("missing_pct", ascending=False)

    report["duplicate_rows"] = int(df.duplicated().sum())
    report["dtypes"] = df.dtypes.astype(str).rename("dtype").to_frame()

    num = df.select_dtypes(include="number")
    cat = df.select_dtypes(exclude="number")
    report["numeric_columns"] = num.columns.tolist()
    report["categorical_columns"] = cat.columns.tolist()
    report["describe_numeric"] = num.describe().T if not num.empty else pd.DataFrame()
    report["describe_categorical"] = cat.describe().T if not cat.empty else pd.DataFrame()

    # 2.outliers (IQR rule)
    rows = []
    for c in num.columns:
        s = num[c].dropna()
        if s.empty or s.nunique() <= 2:      
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append({"column": c, "lower_bound": lo, "upper_bound": hi,
                     "outlier_count": n_out, "outlier_pct": round(n_out / len(s) * 100, 2)})
    report["outliers"] = (pd.DataFrame(rows).set_index("column").sort_values("outlier_pct", ascending=False)
                          if rows else pd.DataFrame())

    
    issues = []
    if report["duplicate_rows"]:
        issues.append(f"{report['duplicate_rows']} fully duplicated rows.")
    high_missing = report["missing"][report["missing"]["missing_pct"] >= 50]
    if len(high_missing):
        issues.append(f"{len(high_missing)} column(s) have >= 50% missing values: "
                      + ", ".join(high_missing.index[:8]) + (" ..." if len(high_missing) > 8 else ""))
    some_missing = int((report["missing"]["missing_count"] > 0).sum())
    if some_missing:
        issues.append(f"{some_missing} of {n_cols} columns contain missing values.")
    const_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if const_cols:
        issues.append("Constant / empty columns: " + ", ".join(const_cols))
    if not report["outliers"].empty:
        heavy = report["outliers"][report["outliers"]["outlier_pct"] >= 5]
        if len(heavy):
            issues.append(f"{len(heavy)} numeric column(s) have >= 5% IQR outliers: "
                          + ", ".join(heavy.index[:8]) + (" ..." if len(heavy) > 8 else ""))
    neg_like = [c for c in num.columns if (num[c] < 0).any()]
    if neg_like:
        issues.append("Columns with negative values (check validity): " + ", ".join(neg_like[:8]))
    
    for c in cat.columns:
        s = cat[c].dropna().astype(str)
        if s.empty:
            continue
        if s.str.strip().str.lower().nunique() < s.nunique():
            issues.append(f"Column '{c}' has inconsistent text casing/spacing.")
    if not issues:
        issues.append("No major data quality issues detected.")
    report["issues"] = issues

    if verbose:
        print(f"DATA QUALITY REPORT  |  {n_rows} rows x {n_cols} columns")
        print(f"Duplicate rows: {report['duplicate_rows']}")
        print(f"Numeric columns: {len(report['numeric_columns'])} | Non-numeric: {len(report['categorical_columns'])}")
        print("\nDetected issues:")
        for i in issues:
            print("  -", i)
    return report



# 3. IQR capping 

class IQRCapper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = (q1 - self.factor * iqr).to_numpy()
        self.upper_ = (q3 + self.factor * iqr).to_numpy()
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_)
        return X.clip(lower=self.lower_, upper=self.upper_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_)



# 4. Automated feature engineering 

FEATURE_RECIPES = [
    ("TG_HDL_ratio", ["LBXTR", "LBDHDD"],
     lambda d: d["LBXTR"] / d["LBDHDD"].replace(0, np.nan),
     "Triglyceride/HDL ratio is a commonly used marker of insulin resistance."),
    ("NonHDL_cholesterol", ["LBXTC", "LBDHDD"],
     lambda d: d["LBXTC"] - d["LBDHDD"],
     "Non-HDL cholesterol summarises all atherogenic lipids in one value."),
    ("Pulse_pressure", ["VNAVEBPXSY", "VNLBAVEBPXDI"],
     lambda d: d["VNAVEBPXSY"] - d["VNLBAVEBPXDI"],
     "Pulse pressure reflects arterial stiffness, which is linked to diabetes."),
    ("Log_insulin", ["LBXIN"],
     lambda d: np.log1p(d["LBXIN"].clip(lower=0)),
     "Insulin is extremely right-skewed; the log version is easier for linear/distance models."),
    ("Waist_to_BMI", ["BMXWAIST", "BMXBMI"],
     lambda d: d["BMXWAIST"] / d["BMXBMI"].replace(0, np.nan),
     "Relates abdominal fat to overall body mass (central obesity)."),
]

for _name, _src, _f, _why in FEATURE_RECIPES:
    assert not set(_src) & set(MODEL_FEATURE_BLACKLIST), f"{_name} uses a forbidden column"


class FeatureEngineer(BaseEstimator, TransformerMixin):
    

    def __init__(self, recipes=None):
        self.recipes = recipes

    def _recipes(self):
        return FEATURE_RECIPES if self.recipes is None else self.recipes

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.active_ = [r[0] for r in self._recipes() if set(r[1]).issubset(X.columns)]
        self.input_columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for name, _src, func, _why in self._recipes():
            if name in self.active_:
                X[name] = func(X).replace([np.inf, -np.inf], np.nan)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.input_columns_ + list(self.active_))



# 5. Pipeline

def build_pipeline(model, scale=False, engineer=False, cap=True):
    steps = []
    if engineer:
        steps.append(("features", FeatureEngineer()))
    if cap:
        steps.append(("cap", IQRCapper(1.5)))
    steps.append(("impute", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)



# 6. Input validation

def validate_inputs(values, ranges):
    errors, clean = [], {}
    for col, v in values.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            clean[col] = np.nan       
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{col}: '{v}' is not a number.")
            continue
        lo, hi = ranges.get(col, (-np.inf, np.inf))
        if not (lo <= v <= hi):
            errors.append(f"{col}: {v} is outside the plausible range [{lo:g}, {hi:g}].")
        clean[col] = v
    return clean, errors



# 7. PDF report (reportlab)

def build_pdf_report(path, sections, title="Diabetes Prediction Using Machine Learning - Report"):
    """sections: list of dicts {heading, paragraphs:[str], table:DataFrame|None, images:[png paths]}"""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    import os

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title=title)
    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    for sec in sections:
        story.append(Paragraph(sec["heading"], styles["Heading2"]))
        for p in sec.get("paragraphs", []):
            story.append(Paragraph(p, styles["BodyText"]))
            story.append(Spacer(1, 4))
        tbl = sec.get("table")
        if tbl is not None and len(tbl):
            data = [list(map(str, tbl.columns))] + [
                [f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
                for row in tbl.itertuples(index=False)]
            t = Table(data, repeatRows=1, hAlign="LEFT")
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f5597")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2fa")]),
            ]))
            story += [Spacer(1, 6), t, Spacer(1, 8)]
        for img in sec.get("images", []):
            if os.path.exists(img):
                story += [Image(img, width=16 * cm, height=9 * cm, kind="proportional"), Spacer(1, 8)]
    doc.build(story)
    return path
