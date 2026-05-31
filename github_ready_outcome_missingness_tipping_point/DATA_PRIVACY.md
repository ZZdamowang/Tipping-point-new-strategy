# Data Privacy and Upload Safety

This repository package is prepared for public code sharing. It does not include row-level study data.

## What is included

- Analysis scripts for exact enumeration, tipping-point scanning, plotting, and three-category assignment windows.
- Manuscript-facing text describing the outcome-missingness tipping-point analysis.
- Reproducibility documentation and run commands.

## What is not included

- Raw Excel workbooks.
- Row-level participant data.
- Per-assignment `.dat` arrays.
- Generated `analysis_output/` directories.
- Any direct patient identifiers.

## Required private input

The scripts expect a private workbook matching this pattern in the repository root:

```text
E_C_*.xlsx
```

The workbook must contain the variables required by the scripts, including:

```text
Group
Sex
Years
Mk-4
Mk-7
PHQ-9
GAD-7
```

Do not commit this workbook to GitHub. The `.gitignore` file excludes Excel workbooks and common raw-data formats by default.

## Safe public outputs

For public reproducibility, prefer sharing:

- Source code.
- Environment files.
- Data dictionaries with variable names and definitions.
- Synthetic example data, if needed.
- Aggregate summary tables that contain no row-level records.
- Run logs with local absolute paths removed.

## Pre-upload checklist

Before uploading, run:

```powershell
rg -n "<LOCAL_PATH>|<DIRECT_IDENTIFIER>|raw_data|E_C_.*xlsx" .
Get-ChildItem -Recurse -File | Sort-Object Length -Descending | Select-Object -First 20 Length,FullName
```

No raw workbook, local absolute path, identifier, or large generated array should be present in the final commit.
