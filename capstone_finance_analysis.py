"""ISM2411 Capstone - Small-Business Loan Portfolio Analysis

Author: [Add your name]
Date: [Add submission date]

Business Questions:
  1. Which industries have the highest recorded default shares?
  2. How does recorded default share vary across credit-score bands?
  3. How do reported profits and losses differ by loan status?

AI Disclosure: AI assistance was used to plan the questions, draft and revise
the code, and prepare report wording. The student should review the code and
results, verify them against the data, and be able to explain each step.
"""

# Raw inspection notes recorded before cleaning capstone_finance.csv:
# - The file has 5,000 rows and 11 columns, one row intended per loan.
# - Application Date has 30 blank cells and mixed formats, including invalid text.
# - Region has 128 blanks; Credit Score has 91 blanks.
# - Loan Amount and Profit are dollar strings; negative Profit values represent losses.
# - Exact duplicate rows are present.
# - Industry has inconsistent case/spaces and the misspellings "constrction" and "Resturants".
# - Employees contains the impossible placeholder 9999; the dataset's other employee counts are small-business sized.
# - Loan Status includes Current, Late, Paid Off, and Default; Current loans are not final outcomes.

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image as PILImage, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "capstone_finance.csv"
DEFAULT_OUTPUT = ROOT
PALETTE = {
    "navy": "#19324D",
    "blue": "#3678A8",
    "teal": "#2F8F83",
    "gold": "#E3A93B",
    "red": "#C55252",
    "gray": "#64748B",
    "light": "#EAF0F5",
}


def parse_money(series: pd.Series) -> pd.Series:
    """Convert currency strings, including -$1,234.00, to numeric values."""
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace(r"\s+", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_data(input_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load and clean the raw file while keeping a record of each decision."""
    # ── 1. LOAD ─────────────────────────────────────────────────────
    raw = pd.read_csv(input_path, dtype="string")
    raw_rows = len(raw)
    print("Raw shape:", raw.shape)
    print(raw.head())
    print("Raw missing values:")
    print(raw.isna().sum())

    # ── 2. CLEAN ────────────────────────────────────────────────────
    # Standardize headers so later code can refer to predictable snake_case names.
    df = raw.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    # A repeated full row is an invoice/loan entered twice, so keep one copy.
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Parse mixed date formats. Invalid and blank dates stay missing because the
    # selected questions do not use dates; retaining those loans avoids biasing
    # the industry and status comparisons.
    original_dates = df["application_date"].astype("string").str.strip()
    date_blank_count = int(original_dates.isna().sum() + original_dates.eq("").fillna(False).sum())
    df["application_date"] = pd.to_datetime(
        original_dates, format="mixed", errors="coerce"
    )
    invalid_date_count = int((original_dates.notna() & df["application_date"].isna()).sum())

    # Convert dollar strings to numbers. Negative profit is a real loss in this
    # dataset, so it is retained rather than treated as an error.
    df["loan_amount"] = parse_money(df["loan_amount"])
    df["profit"] = parse_money(df["profit"])
    for col in ["interest_rate", "term_months", "credit_score", "employees"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print("Numeric summary before sentinel cleanup:")
    print(df[["loan_amount", "interest_rate", "term_months", "credit_score", "employees", "profit"]].describe())

    # Canonicalize text categories, then correct the two misspellings found in
    # value_counts() during inspection.
    df["industry"] = (
        df["industry"].astype("string").str.strip()
        .str.replace(r"\s+", " ", regex=True).str.title()
    )
    industry_fixes = {"Constrction": "Construction", "Resturants": "Restaurants"}
    typo_count = int(df["industry"].isin(industry_fixes).sum())
    df["industry"] = df["industry"].replace(industry_fixes)
    df["region"] = (
        df["region"].astype("string").str.strip()
        .str.replace(r"\s+", " ", regex=True).str.title()
    )
    region_missing = df["region"].isna() | df["region"].eq("").fillna(False)
    region_missing_count = int(region_missing.sum())
    df.loc[region_missing, "region"] = "Unknown"
    df["loan_status"] = (
        df["loan_status"].astype("string").str.strip()
        .str.replace(r"\s+", " ", regex=True).str.title()
    )

    # The value 9999 is an impossible employee-count placeholder for this small-
    # business dataset. Replace that sentinel with the valid-data median and add
    # a flag so the imputation remains visible to anyone using the clean file.
    impossible_employee = df["employees"].eq(9999) | df["employees"].lt(0)
    df["employees_was_imputed"] = impossible_employee | df["employees"].isna()
    df.loc[impossible_employee, "employees"] = np.nan
    employee_median = float(df["employees"].median())
    df["employees"] = df["employees"].fillna(employee_median).round().astype("Int64")

    # Keep missing credit scores visible, use the median only to make the clean
    # file complete, and exclude imputed scores from the score-band analysis.
    impossible_score = ~df["credit_score"].between(300, 850) & df["credit_score"].notna()
    df.loc[impossible_score, "credit_score"] = np.nan
    df["credit_score_was_imputed"] = df["credit_score"].isna()
    credit_score_median = float(df["credit_score"].median())
    df["credit_score"] = df["credit_score"].fillna(credit_score_median).round().astype("Int64")

    # Loan amount is essential to a loan record. Exclude rows only if it is
    # missing or non-positive; there are no such rows in the supplied file.
    invalid_loan_amount = df["loan_amount"].isna() | df["loan_amount"].le(0)
    invalid_loan_amount_count = int(invalid_loan_amount.sum())
    df = df.loc[~invalid_loan_amount].copy()

    cleaning = {
        "raw_rows": raw_rows,
        "duplicate_rows_removed": duplicate_rows,
        "clean_rows": len(df),
        "blank_dates": date_blank_count,
        "invalid_nonblank_dates": invalid_date_count,
        "industry_typos_fixed": typo_count,
        "missing_regions_filled_unknown": region_missing_count,
        "credit_scores_imputed_median": int(df["credit_score_was_imputed"].sum()),
        "employee_counts_imputed_median": int(df["employees_was_imputed"].sum()),
        "employee_median": int(employee_median),
        "credit_score_median": int(credit_score_median),
        "invalid_loan_amount_rows_removed": invalid_loan_amount_count,
        "invalid_credit_scores_replaced": int(impossible_score.sum()),
        "dates_missing_after_parse": int(df["application_date"].isna().sum()),
    }
    return df, cleaning


def rate_text(rate: float) -> str:
    return f"{rate:.1%}"


def money_text(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def chart_font(size: int, bold: bool = False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    font_path = Path("C:/Windows/Fonts") / name
    if font_path.exists():
        return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default(size=size)


def chart_canvas(title: str, subtitle: str, width: int = 1800, height: int = 820):
    image = PILImage.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 34), title, fill=PALETTE["navy"], font=chart_font(42, True))
    draw.text((72, 92), subtitle, fill=PALETTE["gray"], font=chart_font(24))
    return image, draw


def prepare_analysis(df: pd.DataFrame) -> dict:
    """Calculate the three business-question summaries from the cleaned rows."""
    # ── 3. DERIVED COLUMNS ──────────────────────────────────────────
    work = df.copy()
    work["is_default"] = work["loan_status"].eq("Default")

    # ── 4. DESCRIPTIVE SUMMARY ──────────────────────────────────────
    print("Clean shape:", work.shape)
    print("Clean loan-status counts:")
    print(work["loan_status"].value_counts())
    print("Clean numeric summary:")
    print(work[["loan_amount", "interest_rate", "term_months", "credit_score", "employees", "profit"]].describe())

    # ── 5. BUSINESS QUESTION 1 ──────────────────────────────────────
    industry = (
        work.groupby("industry", observed=True)
        .agg(loans=("loan_id", "size"), defaults=("is_default", "sum"))
        .assign(default_rate=lambda x: x["defaults"] / x["loans"])
        .sort_values("default_rate", ascending=False)
    )

    # Imputed credit scores are not used here. The comparison reflects only
    # observed borrower scores rather than assigning missing borrowers a band.
    # ── 6. BUSINESS QUESTION 2 ──────────────────────────────────────
    observed_score = work.loc[~work["credit_score_was_imputed"]].copy()
    observed_score["credit_band"] = pd.cut(
        observed_score["credit_score"].astype(float),
        bins=[-np.inf, 600, 660, 720, np.inf],
        labels=["<=600", "601-660", "661-720", ">720"],
        right=True,
        ordered=True,
    )
    score = (
        observed_score.groupby("credit_band", observed=True)
        .agg(loans=("loan_id", "size"), defaults=("is_default", "sum"))
        .assign(default_rate=lambda x: x["defaults"] / x["loans"])
        .reindex(["<=600", "601-660", "661-720", ">720"])
    )

    # ── 7. BUSINESS QUESTION 3 ──────────────────────────────────────
    status = (
        work.groupby("loan_status", observed=True)
        .agg(loans=("loan_id", "size"), net_profit=("profit", "sum"), mean_profit=("profit", "mean"))
        .sort_values("net_profit", ascending=False)
    )

    top_industry = industry.iloc[0]
    low_industry = industry.iloc[-1]
    low_score = score.loc["<=600"]
    high_score = score.loc[">720"]
    default_profit = float(status.loc["Default", "net_profit"])
    total_profit = float(work["profit"].sum())
    total_defaults = int(work["is_default"].sum())

    return {
        "industry": industry,
        "score": score,
        "status": status,
        "top_industry_name": str(industry.index[0]),
        "top_industry_rate": float(top_industry["default_rate"]),
        "top_industry_defaults": int(top_industry["defaults"]),
        "top_industry_loans": int(top_industry["loans"]),
        "low_industry_name": str(industry.index[-1]),
        "low_industry_rate": float(low_industry["default_rate"]),
        "low_industry_defaults": int(low_industry["defaults"]),
        "low_industry_loans": int(low_industry["loans"]),
        "low_score_rate": float(low_score["default_rate"]),
        "low_score_defaults": int(low_score["defaults"]),
        "low_score_loans": int(low_score["loans"]),
        "high_score_rate": float(high_score["default_rate"]),
        "high_score_defaults": int(high_score["defaults"]),
        "high_score_loans": int(high_score["loans"]),
        "score_gap_pp": float((low_score["default_rate"] - high_score["default_rate"]) * 100),
        "default_profit": default_profit,
        "total_profit": total_profit,
        "total_defaults": total_defaults,
        "overall_default_rate": total_defaults / len(work),
    }


def make_charts(analysis: dict, output_dir: Path) -> dict[str, Path]:
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    saved = {}

    # Question 1: observed default share by industry.
    industry = analysis["industry"].sort_values("default_rate", ascending=True)
    image, draw = chart_canvas(
        "Recorded Default Share by Industry",
        "Loans marked Default as a share of all loans in each industry",
    )
    plot_left, plot_right, plot_top = 435, 1535, 155
    row_step, bar_height = 68, 35
    plot_bottom = plot_top + row_step * len(industry)
    draw.text((72, 143), "Industry", fill=PALETTE["gray"], font=chart_font(19))
    max_rate = float(industry["default_rate"].max() * 100)
    axis_max = max(10, int(np.ceil(max_rate / 5) * 5 + 5))
    for tick in range(0, axis_max + 1, 5):
        x = plot_left + (plot_right - plot_left) * tick / axis_max
        draw.line((x, plot_top - 12, x, plot_bottom), fill="#E4EAF0", width=2)
        draw.text((x, plot_bottom + 18), f"{tick}%", fill=PALETTE["gray"], font=chart_font(20), anchor="mt")
    for i, (name, row) in enumerate(industry.iterrows()):
        y = plot_top + i * row_step + (row_step - bar_height) // 2
        draw.text((plot_left - 22, y + bar_height // 2), str(name), fill=PALETTE["navy"], font=chart_font(23), anchor="rm")
        bar_width = (plot_right - plot_left) * float(row["default_rate"] * 100) / axis_max
        draw.rounded_rectangle((plot_left, y, plot_left + bar_width, y + bar_height), radius=8, fill=PALETTE["blue"])
        draw.text((plot_left + bar_width + 14, y + bar_height // 2),
                  f"{row['default_rate']:.1%}  (n={int(row['loans'])})", fill=PALETTE["navy"], font=chart_font(21), anchor="lm")
    draw.text(((plot_left + plot_right) // 2, plot_bottom + 63), "Recorded default share", fill=PALETTE["gray"], font=chart_font(22), anchor="mt")
    path = charts_dir / "industry_default_rate.png"
    image.save(path, dpi=(180, 180), optimize=True)
    saved["industry"] = path

    # Question 2: observed-score-only default share by credit band.
    score = analysis["score"]
    image, draw = chart_canvas(
        "Recorded Default Share by Credit-Score Band",
        "Observed credit scores only; median-imputed scores are excluded",
    )
    plot_left, plot_right, plot_top, plot_bottom = 165, 1725, 170, 655
    draw.text((plot_left, 137), "Recorded default share", fill=PALETTE["gray"], font=chart_font(19))
    values = score["default_rate"] * 100
    max_rate = float(values.max())
    axis_max = max(10, int(np.ceil(max_rate / 5) * 5 + 5))
    for tick in range(0, axis_max + 1, 5):
        y = plot_bottom - (plot_bottom - plot_top) * tick / axis_max
        draw.line((plot_left, y, plot_right, y), fill="#E4EAF0", width=2)
        draw.text((plot_left - 18, y), f"{tick}%", fill=PALETTE["gray"], font=chart_font(20), anchor="rm")
    bar_colors = [PALETTE["red"], PALETTE["gold"], PALETTE["teal"], PALETTE["blue"]]
    slot = (plot_right - plot_left) / len(score)
    bar_width = 205
    for i, (band, row) in enumerate(score.iterrows()):
        x_center = plot_left + slot * (i + 0.5)
        bar_height = (plot_bottom - plot_top) * float(row["default_rate"] * 100) / axis_max
        draw.rounded_rectangle((x_center - bar_width/2, plot_bottom - bar_height, x_center + bar_width/2, plot_bottom), radius=10, fill=bar_colors[i])
        draw.text((x_center, plot_bottom - bar_height - 16), f"{row['default_rate']:.1%}", fill=PALETTE["navy"], font=chart_font(25, True), anchor="ms")
        draw.text((x_center, plot_bottom + 22), str(band), fill=PALETTE["navy"], font=chart_font(23, True), anchor="mt")
        draw.text((x_center, plot_bottom + 55), f"n={int(row['loans'])}", fill=PALETTE["gray"], font=chart_font(20), anchor="mt")
    draw.text(((plot_left + plot_right) // 2, 760), "Credit-score band", fill=PALETTE["gray"], font=chart_font(22), anchor="mt")
    path = charts_dir / "credit_score_default_rate.png"
    image.save(path, dpi=(180, 180), optimize=True)
    saved["score"] = path

    # Question 3: total reported profit/loss by status. Negative values are losses.
    status = analysis["status"].sort_values("net_profit", ascending=True)
    image, draw = chart_canvas(
        "Total Reported Profit or Loss by Loan Status",
        "Sum of the Profit field; negative totals represent reported losses",
    )
    plot_left, plot_right, plot_top, plot_bottom = 145, 1735, 180, 650
    values = status["net_profit"] / 1_000_000
    max_positive = max(float(values.max()), 0)
    max_negative = max(abs(float(values.min())), 0)
    top_range = max_positive * 1.3 if max_positive else 0.1
    bottom_range = max_negative * 1.3 if max_negative else 0.1
    zero_y = plot_top + (plot_bottom - plot_top) * top_range / (top_range + bottom_range)
    scale = (plot_bottom - plot_top) / (top_range + bottom_range)
    tick_step = 5 if max(max_negative, max_positive) >= 15 else (2 if max(max_negative, max_positive) >= 7 else 1)
    min_tick = -int(np.ceil(max_negative / tick_step) * tick_step)
    max_tick = int(np.ceil(max_positive / tick_step) * tick_step)
    draw.text((plot_left, 145), "Net reported profit/loss ($ millions)", fill=PALETTE["gray"], font=chart_font(19))
    for tick in range(min_tick, max_tick + tick_step, tick_step):
        if tick == 0:
            continue
        y = zero_y - tick * scale
        if plot_top <= y <= plot_bottom:
            draw.line((plot_left, y, plot_right, y), fill="#E4EAF0", width=2)
            tick_label = f"-${abs(tick)}M" if tick < 0 else f"${tick}M"
            draw.text((plot_left - 14, y), tick_label, fill=PALETTE["gray"], font=chart_font(19), anchor="rm")
    draw.line((plot_left, zero_y, plot_right, zero_y), fill=PALETTE["gray"], width=3)
    slot = (plot_right - plot_left) / len(status)
    bar_width = 230
    for i, (loan_status, row) in enumerate(status.iterrows()):
        x_center = plot_left + slot * (i + 0.5)
        value = float(row["net_profit"]) / 1_000_000
        y_value = zero_y - value * scale
        y0, y1 = sorted((zero_y, y_value))
        fill = PALETTE["red"] if value < 0 else PALETTE["teal"]
        draw.rounded_rectangle((x_center - bar_width/2, y0, x_center + bar_width/2, y1), radius=8, fill=fill)
        label_y = y_value - 12 if value >= 0 else y_value + 12
        draw.text((x_center, label_y), money_text(float(row["net_profit"])), fill=PALETTE["navy"], font=chart_font(21, True), anchor="ms" if value >= 0 else "mt")
        draw.text((x_center, plot_bottom + 24), str(loan_status), fill=PALETTE["navy"], font=chart_font(22, True), anchor="mt")
        draw.text((x_center, plot_bottom + 58), f"n={int(row['loans'])}", fill=PALETTE["gray"], font=chart_font(19), anchor="mt")
    draw.text(((plot_left + plot_right) // 2, 765), "Loan status", fill=PALETTE["gray"], font=chart_font(22), anchor="mt")
    path = charts_dir / "profit_by_loan_status.png"
    image.save(path, dpi=(180, 180), optimize=True)
    saved["status"] = path

    return saved


def build_report(df: pd.DataFrame, cleaning: dict, analysis: dict, charts: dict, output_path: Path) -> None:
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=20, leading=24, alignment=TA_LEFT, textColor=colors.HexColor(PALETTE["navy"]),
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="Subtitle", parent=styles["Normal"], fontSize=9.2, leading=13,
        textColor=colors.HexColor(PALETTE["gray"]), spaceAfter=9,
    ))
    styles.add(ParagraphStyle(
        name="Section", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=12.2, leading=15, textColor=colors.HexColor(PALETTE["navy"]),
        spaceBefore=5, spaceAfter=3,
    ))
    styles.add(ParagraphStyle(
        name="BodySmall", parent=styles["BodyText"], fontSize=8.4, leading=11,
        alignment=TA_LEFT, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="NoteSmall", parent=styles["BodyText"], fontSize=7.3, leading=9.2,
        textColor=colors.HexColor(PALETTE["gray"]), spaceAfter=3,
    ))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor(PALETTE["light"]))
        canvas.line(0.58 * inch, 0.45 * inch, 7.92 * inch, 0.45 * inch)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor(PALETTE["gray"]))
        canvas.drawString(0.6 * inch, 0.28 * inch, "ISM2411 Capstone | Small-Business Loan Portfolio")
        canvas.drawRightString(7.9 * inch, 0.28 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(output_path), pagesize=letter,
        leftMargin=0.58 * inch, rightMargin=0.58 * inch,
        topMargin=0.52 * inch, bottomMargin=0.62 * inch,
        title="Small-Business Loan Portfolio Analysis",
        author="[Add student name]",
    )
    story = []
    story.append(Paragraph("Small-Business Loan Portfolio", styles["ReportTitle"]))
    story.append(Paragraph(
        "Finance / Economics | Author: [Your Name] | Date: [Submission Date] | Florida community bank | "
        f"5,000 raw rows, {len(df):,} rows after duplicate removal", styles["Subtitle"]
    ))
    story.append(Paragraph(
        "This analysis describes the loan statuses and reported profit/loss in the supplied dataset. "
        "A recorded Default share is a snapshot measure, not a forecast of future default.",
        styles["BodySmall"]
    ))

    kpi_data = [
        ["Clean loans", "Recorded Defaults", "Recorded Default Share", "Net Reported Profit"],
        [f"{len(df):,}", f"{analysis['total_defaults']:,}", rate_text(analysis["overall_default_rate"]), money_text(analysis["total_profit"])],
    ]
    kpi = Table(kpi_data, colWidths=[1.55*inch, 1.55*inch, 1.72*inch, 1.86*inch])
    kpi.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor(PALETTE["navy"])),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTNAME", (0,1), (-1,1), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
        ("ALIGN", (0,0), (-1,-1), "CENTER"),
        ("BACKGROUND", (0,1), (-1,1), colors.HexColor("#F3F6F9")),
        ("BOX", (0,0), (-1,-1), 0.6, colors.HexColor(PALETTE["light"])),
        ("INNERGRID", (0,0), (-1,-1), 0.35, colors.HexColor(PALETTE["light"])),
        ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]))
    story.extend([kpi, Spacer(1, 5)])

    story.append(Paragraph("Question 1 | Which industries have the highest recorded default shares?", styles["Section"]))
    story.append(Paragraph(
        f"{analysis['top_industry_name']} had the highest recorded default share at "
        f"{rate_text(analysis['top_industry_rate'])} ({analysis['top_industry_defaults']:,} of "
        f"{analysis['top_industry_loans']:,} loans). {analysis['low_industry_name']} had the lowest at "
        f"{rate_text(analysis['low_industry_rate'])} ({analysis['low_industry_defaults']:,} of "
        f"{analysis['low_industry_loans']:,}). All industries have large samples in this file.",
        styles["BodySmall"]
    ))
    img1 = Image(str(charts["industry"]), width=6.95*inch, height=3.15*inch, kind="proportional")
    img1.hAlign = "CENTER"
    story.append(img1)

    story.append(Paragraph("Question 2 | How does recorded default share vary across credit-score bands?", styles["Section"]))
    story.append(Paragraph(
        f"Among loans with observed credit scores, the <=600 band had a "
        f"{rate_text(analysis['low_score_rate'])} recorded default share "
        f"({analysis['low_score_defaults']:,}/{analysis['low_score_loans']:,}), versus "
        f"{rate_text(analysis['high_score_rate'])} for scores above 720 "
        f"({analysis['high_score_defaults']:,}/{analysis['high_score_loans']:,}). "
        f"The gap is {analysis['score_gap_pp']:.1f} percentage points.",
        styles["BodySmall"]
    ))
    img2 = Image(str(charts["score"]), width=6.95*inch, height=3.15*inch, kind="proportional")
    img2.hAlign = "CENTER"
    story.append(img2)

    story.append(PageBreak())
    story.append(Paragraph("Question 3 | How do reported profits and losses differ by loan status?", styles["Section"]))
    default_status = analysis["status"].loc["Default"]
    paid_off_status = analysis["status"].loc["Paid Off"]
    story.append(Paragraph(
        f"Loans marked Default had a combined reported loss of {money_text(analysis['default_profit'])}. "
        f"Loans marked Paid Off had combined reported profit of {money_text(float(paid_off_status['net_profit']))}. "
        f"The full file's net reported profit across all statuses was {money_text(analysis['total_profit'])}. "
        "These totals are descriptive and can be affected by loan size.", styles["BodySmall"]
    ))
    img3 = Image(str(charts["status"]), width=6.95*inch, height=3.15*inch, kind="proportional")
    img3.hAlign = "CENTER"
    story.append(img3)

    story.append(Paragraph("Conclusion and recommendation", styles["Section"]))
    story.append(Paragraph(
        f"The strongest pattern to investigate is the recorded default gap by credit score: "
        f"{analysis['score_gap_pp']:.1f} percentage points between the <=600 and >720 bands. "
        "The bank could review lower-score applications more closely and compare industry patterns "
        "before changing policy. It should test loan size, term, and application date together before "
        "making decisions, since these charts show relationships rather than causes. It should also "
        "track loan cohorts until repayment or default; most records are still Current, so their final "
        "outcomes are not yet known.", styles["BodySmall"]
    ))

    story.append(Paragraph("Cleaning and scope", styles["Section"]))
    cleaning_lines = [
        f"Removed {cleaning['duplicate_rows_removed']} exact duplicate rows; retained {cleaning['clean_rows']:,} loan records.",
        f"Parsed mixed date formats; {cleaning['dates_missing_after_parse']} dates remain blank/invalid and are not used in these questions.",
        f"Converted dollar text to numeric values and corrected {cleaning['industry_typos_fixed']} misspelled industry entries.",
        f"Filled {cleaning['missing_regions_filled_unknown']} missing regions as Unknown; imputed {cleaning['employee_counts_imputed_median']} impossible/missing employee counts with median {cleaning['employee_median']}.",
        f"Imputed {cleaning['credit_scores_imputed_median']} missing/invalid credit scores with median {cleaning['credit_score_median']} in the clean file, flagged them, and excluded them from Question 2.",
    ]
    for line in cleaning_lines:
        story.append(Paragraph("- " + line, styles["NoteSmall"]))
    story.append(Paragraph(
        "AI Disclosure: AI assistance was used to plan questions, draft and revise code, and prepare report wording. "
        "The student should review and understand the analysis before submitting.", styles["NoteSmall"]
    ))
    story.append(Paragraph("Source: supplied capstone_finance.csv. Dollar values are nominal as provided.", styles["NoteSmall"]))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and analyze the finance capstone loan portfolio.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to the raw capstone CSV.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Folder for clean data, charts, and PDF report.")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "charts").mkdir(exist_ok=True)
    (output_dir / "data").mkdir(exist_ok=True)

    if not args.data.exists():
        raise FileNotFoundError(f"Could not find input CSV: {args.data}")

    df, cleaning = clean_data(args.data)
    analysis = prepare_analysis(df)
    charts = make_charts(analysis, output_dir)
    report_path = output_dir / "finance_capstone_report.pdf"
    build_report(df, cleaning, analysis, charts, report_path)

    # ── 8. SAVE CLEAN DATA ──────────────────────────────────────────
    clean_path = output_dir / "data" / "clean_data.csv"
    df.to_csv(clean_path, index=False)

    findings = {
        "cleaning": cleaning,
        "questions": {
            "highest_industry_default_share": {
                "industry": analysis["top_industry_name"],
                "rate": analysis["top_industry_rate"],
                "defaults": analysis["top_industry_defaults"],
                "loans": analysis["top_industry_loans"],
            },
            "lowest_industry_default_share": {
                "industry": analysis["low_industry_name"],
                "rate": analysis["low_industry_rate"],
                "defaults": analysis["low_industry_defaults"],
                "loans": analysis["low_industry_loans"],
            },
            "credit_score_comparison": {
                "<=600_rate": analysis["low_score_rate"],
                "<=600_defaults": analysis["low_score_defaults"],
                "<=600_loans": analysis["low_score_loans"],
                ">720_rate": analysis["high_score_rate"],
                ">720_defaults": analysis["high_score_defaults"],
                ">720_loans": analysis["high_score_loans"],
                "gap_percentage_points": analysis["score_gap_pp"],
            },
            "default_status_net_profit": analysis["default_profit"],
            "paid_off_status_net_profit": float(analysis["status"].loc["Paid Off", "net_profit"]),
            "portfolio_net_profit": analysis["total_profit"],
            "overall_recorded_default_share": analysis["overall_default_rate"],
        },
        "status_summary": analysis["status"].reset_index().to_dict(orient="records"),
    }
    print(json.dumps(findings, indent=2, default=str))
    print(f"\nClean data saved to: {clean_path}")
    print(f"Report saved to: {report_path}")
    print(f"Charts saved to: {output_dir / 'charts'}")


if __name__ == "__main__":
    main()
