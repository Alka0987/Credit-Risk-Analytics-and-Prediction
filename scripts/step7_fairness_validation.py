import pandas as pd
from pathlib import Path

base = Path(".")
out = base / "reports" / "step7_fairness"
out.mkdir(parents=True, exist_ok=True)

files = {
    "Candidate_B": base / "data/processed/step6_2/candidate_b_scorecard_policy_val.parquet",
    "Candidate_C": base / "data/processed/step6_2/candidate_c_scorecard_policy_val.parquet"
}

gender_rows = []
age_rows = []
marital_rows = []

for candidate, path in files.items():
    df = pd.read_parquet(path)

    for group, g in df.groupby("CODE_GENDER"):
        if group == "XNA":
            continue
        gender_rows.append({
            "Candidate": candidate,
            "Group": group,
            "Applicants": len(g),
            "Defaults": int(g["TARGET"].sum()),
            "Default_Rate_%": round(g["TARGET"].mean() * 100, 2),
            "Approval_Rate_%": round((g["policy_decision"] == "Approve").mean() * 100, 2)
        })

    df["age_group"] = pd.cut(
        df["age_years"], [0, 35, 50, 62, 120],
        labels=["Under 35", "35-50", "50-62", "62+"], right=False
    )

    for group, g in df.groupby("age_group", observed=False):
        if len(g) == 0:
            continue
        age_rows.append({
            "Candidate": candidate,
            "Group": str(group),
            "Applicants": len(g),
            "Defaults": int(g["TARGET"].sum()),
            "Default_Rate_%": round(g["TARGET"].mean() * 100, 2),
            "Approval_Rate_%": round((g["policy_decision"] == "Approve").mean() * 100, 2)
        })

    for group, g in df.groupby("NAME_FAMILY_STATUS"):
        marital_rows.append({
            "Candidate": candidate,
            "Group": group,
            "Applicants": len(g),
            "Defaults": int(g["TARGET"].sum()),
            "Default_Rate_%": round(g["TARGET"].mean() * 100, 2),
            "Approval_Rate_%": round((g["policy_decision"] == "Approve").mean() * 100, 2)
        })

gender = pd.DataFrame(gender_rows)
age = pd.DataFrame(age_rows)
marital = pd.DataFrame(marital_rows)

for table, group_col in [(gender, "Group"), (age, "Group"), (marital, "Group")]:
    table["AIR_%"] = table.groupby("Candidate")["Approval_Rate_%"].transform(
        lambda x: (x / x.max() * 100).round(2)
    )

gender.to_csv(out / "step7_gender_fairness.csv", index=False)
age.to_csv(out / "step7_age_fairness.csv", index=False)
marital.to_csv(out / "step7_marital_fairness.csv", index=False)

report = [
    "# Step 7 - Fairness Validation",
    "",
    "## Scope",
    "- Evaluated Candidate B and Candidate C on the Step 6.2 validation dataset.",
    "- Approval rate is the percentage of applicants with policy_decision = Approve.",
    "- AIR is each subgroup approval rate divided by the highest subgroup approval rate within that candidate.",
    "- 80% is used only as a diagnostic four-fifths heuristic, not as proof of discrimination or legal compliance.",
    "- This analysis does not establish fairness or unfairness and uses the existing validation holdout, not an external dataset.",
    "",
    "## Gender Results",
    gender.to_markdown(index=False),
    "",
    "## Age Results",
    age.to_markdown(index=False),
    "",
    "## Marital Status Results",
    marital.to_markdown(index=False),
    "",
    "## Interpretation",
    "- Review groups with AIR below 80% for potential approval-rate disparities.",
    "- Differences may reflect risk patterns, model inputs, or correlated variables; further investigation is required.",
    "- This audit does not change model features, model parameters, or policy thresholds."
]

(out / "step7_fairness_validation_report.md").write_text("\n".join(report), encoding="utf-8")

print("Step 7 Fairness Validation Completed")
print("Gender, age and marital status CSV files saved.")
print("Report saved:", out / "step7_fairness_validation_report.md")
