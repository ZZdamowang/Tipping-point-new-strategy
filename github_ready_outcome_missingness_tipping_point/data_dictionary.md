# Data Dictionary

The public repository does not include row-level data. This dictionary documents the minimum input schema expected by the scripts.

Place a private workbook matching `E_C_*.xlsx` in the repository root before running the analysis. Do not commit the workbook.

## Required Columns

| Column | Type | Description |
|---|---|---|
| `Group` | categorical | Study group. Expected values are case/control codes such as `E` and `C`. |
| `Sex` | categorical | Sex. The scripts encode male as `Sex_male = 1` when the value is `M`. |
| `Years` | numeric | Age in years. Analyses are restricted to 12-50 years. |
| `Mk-4` | numeric | Serum MK-4 concentration. The scripts rename this column internally to `Mk4`. |
| `Mk-7` | numeric | Serum MK-7 concentration. The scripts rename this column internally to `Mk7`. |
| `PHQ-9` | numeric or ordinal category | PHQ-9 analytical score category, coded 0-4 in the study dataset. Measured in cases and structurally unmeasured in controls. |
| `GAD-7` | numeric or ordinal category | GAD-7 analytical score category, coded 0-4 in the study dataset. Measured in cases and structurally unmeasured in controls. |

## Derived Variables

| Derived variable | Definition |
|---|---|
| `logMk4_z` | Natural-log-transformed MK-4, standardized to mean 0 and SD 1. |
| `logMk7_z` | Natural-log-transformed MK-7, standardized to mean 0 and SD 1. |
| `Years_z` | Age standardized to mean 0 and SD 1. |
| `Sex_male` | Indicator for male sex. |
| `Outcome_01_vs_234` | Binary outcome: categories 0-1 versus categories 2-4. |
| `Outcome_3cat` | Three-category outcome: 0, 12, and 34. |

## Privacy Notes

Do not add direct identifiers, dates of birth, hospital IDs, contact details, addresses, or free-text clinical notes to the public repository.
