# Outcome-Missingness Tipping-Point Analysis: Manuscript Text

This file separates manuscript-ready text from the longer reproducibility notes intended for GitHub.

## Methods

### Outcome-missingness tipping-point analysis

PHQ-9 and GAD-7 score categories were not measured in the control group by design. To evaluate whether this structural outcome missingness could materially affect the MK-7 signal, we conducted an outcome-missingness tipping-point analysis rather than assigning a single imputed outcome distribution to controls. All analyses used the 12-50-year study frame. After exclusion of one case with missing PHQ-9/GAD-7 data, the sensitivity models included 161 cases with measured outcomes and 104 controls with assigned hypothetical outcomes.

For the binary analysis, PHQ-9 and GAD-7 were dichotomized as categories 0-1 versus categories 2-4. For a fixed number K of controls assigned to the higher-symptom category, the remaining controls were assigned to the lower-symptom category. At K = 4, corresponding to an approximately 4% control-group event rate, all possible control-outcome assignments were exactly enumerated. To identify tipping points, K was then varied from 4 to 35, and 1,000,000 fixed-event-count assignments were sampled for each K. Within each assignment, we fitted the logistic regression model

```text
Outcome_01_vs_234 ~ logMK4_z + logMK7_z + age_z + male
```

where MK-4 and MK-7 were natural-log transformed and standardized. Group was not included as a covariate because the analysis was designed to test sensitivity to alternative unmeasured control outcomes, not to estimate the independent effect of case-control status. For each K, we summarized the assignment distribution of MK-7 odds ratios, P values, and the proportion of assignments in which MK-7 reached P < 0.05. Two tipping points were defined: the smallest control event rate at which fewer than 95% of assignments remained significant, and the smallest control event rate at which fewer than 50% of assignments remained significant.

As a three-category extension, controls were assigned to categories 0, 12, and 34, where category 12 denotes original score categories 1-2 and category 34 denotes original score categories 3-4. For each pair of control quotas (k12, k34), repeated assignments were evaluated using multinomial logistic regression with category 0 as the reference:

```text
Outcome_3cat ~ logMK4_z + logMK7_z + age_z + male
```

The heatmap metric was the proportion of assignments in which both non-reference MK-7 contrasts, 12 versus 0 and 34 versus 0, were statistically significant and directionally consistent with OR < 1. This double-intersection criterion was used to display a stricter form of robustness across symptom-category assumptions.

## Optimized Figure 2 Legend

Figure 2. Outcome-missingness tipping-point analysis for MK-7 associations with PHQ-9 and GAD-7 score categories under unmeasured control-group outcomes.

(a) Significance-rate comparison for MK-4 and MK-7 across assumed PHQ-9 event rates in controls. (b) MK-7 odds-ratio distribution across PHQ-9 control-event assignments. (c) Three-category PHQ-9 double-intersection heatmap, showing the proportion of assignments in which both MK-7 contrasts, categories 1-2 versus 0 and categories 3-4 versus 0, remained significant with OR < 1. (d) Significance-rate comparison for MK-4 and MK-7 across assumed GAD-7 event rates in controls. (e) MK-7 odds-ratio distribution across GAD-7 control-event assignments. (f) Three-category GAD-7 double-intersection heatmap using the same criterion as panel c.

Binary panels used the 0-1 versus 2-4 categorization. For each assumed number of controls in the higher-symptom category, control outcomes were repeatedly assigned under a fixed-event-count scheme and the proportion of assignments yielding P < 0.05 was calculated. In the three-category panels, control participants were assigned to categories 0, 12, or 34; colors indicate the percentage of assignments in which both non-reference MK-7 contrasts were significant and directionally consistent. These analyses test robustness to unmeasured control outcomes and do not estimate the true symptom distribution in controls.

## Optimized Results Text

We next evaluated whether the absence of PHQ-9 and GAD-7 measurements in controls could explain the MK-7 signal by performing an outcome-missingness tipping-point analysis (Figure 2). In the binary framework, PHQ-9 and GAD-7 score categories were coded as 0-1 versus 2-4, and controls were assigned hypothetical higher-symptom events under fixed event counts. At an approximately 4% assumed control event rate (K = 4 of 104 controls), exact enumeration covered 4,598,126 possible control-outcome assignments for each outcome. For PHQ-9, the median MK-7 OR was 0.624 (2.5th-97.5th percentile assignment range, 0.580-0.683), with a median P value of 0.00531; MK-7 reached P < 0.05 in 99.94% of assignments. For GAD-7, the median MK-7 OR was 0.576 (0.531-0.637), with a median P value of 0.00203; MK-7 reached P < 0.05 in 99.999% of assignments. In contrast, MK-4 did not show stable significance under the same assignment framework.

As the assumed control event rate increased, the proportion of assignments supporting an inverse MK-7 association declined. For PHQ-9, the MK-7 significance rate first fell below the 95% stability threshold when 8.65% of controls were assigned to categories 2-4, and fell below the 50% majority-significance threshold at 17.31%. For GAD-7, the corresponding tipping points were 11.54% and 22.12%, respectively. Thus, the GAD-7 signal was more tolerant of increasing assumed control-group symptom burden than the PHQ-9 signal.

The three-category extension evaluated a stricter setting in which controls were assigned to categories 0, 12, and 34. The heatmaps summarize the proportion of assignments in which MK-7 remained significant with OR < 1 for both non-reference contrasts, 12 versus 0 and 34 versus 0. In the displayed PHQ-9 window (k12 <= 20 and k34 <= 10), the median double-intersection rate was 69.5%; in the displayed GAD-7 window (k12 <= 30 and k34 <= 30), the median double-intersection rate was 69.3%. These heatmaps support the binary tipping-point results while illustrating where the MK-7 signal becomes more sensitive to increasingly adverse three-category control-outcome assumptions.

## Discussion Text

The outcome-missingness tipping-point analysis addresses a key design limitation of the study: PHQ-9 and GAD-7 were structurally unmeasured in controls. Rather than imputing a single control-group outcome distribution, we examined a spectrum of fixed-event-rate assignments and asked how far the assumed control symptom burden would need to shift before the MK-7 signal was no longer stable. This approach is conceptually related to tipping-point analyses used to evaluate missing outcome assumptions in clinical trials [19], but here it was applied to structural nonmeasurement of psychiatric outcomes in a case-control biomarker study.

The analysis suggests that the inverse MK-7 signal is unlikely to be explained by a modest level of unmeasured psychological symptoms in controls. Under the binary framework, PHQ-9 required an assumed control event rate of 8.65% before fewer than 95% of assignments remained significant and 17.31% before fewer than half of assignments remained significant. The corresponding GAD-7 thresholds were higher, at 11.54% and 22.12%. These values should not be interpreted as estimates of true control-group prevalence. Instead, they define the boundary conditions under which the observed MK-7 association would lose assignment-level stability.

The computational implementation is also relevant to reproducibility. Exact enumeration was feasible for the low-event binary setting, and GPU-accelerated tensor computation enabled large-scale repeated assignment models across broader binary and three-category settings. The main strength of this framework is that it makes the missing-outcome assumption explicit and auditable: readers can inspect the event-rate grid, assignment mechanism, model specification, and tipping-point criteria. However, this sensitivity analysis does not replace direct measurement of PHQ-9 and GAD-7 in controls, does not estimate causal effects, and does not resolve residual confounding. Future studies should administer the same psychological instruments to both cases and controls to validate these assignment-based robustness findings.

## Wording Notes

- Avoid saying "fully adjusted" for Figure 2 unless a newer script explicitly includes batch, thyroid function, and hematological covariates. The traceable Figure 2 models are age- and sex-adjusted.
- Avoid saying controls "reported" PHQ-9 or GAD-7 categories. Use "were assigned", "were assumed to have", or "under assumed control event rates".
- Avoid saying all scenarios were exhaustively enumerated. K = 4 was exactly enumerated; the tipping curves used 1,000,000 sampled assignments per K.
- Define 01, 12, 34 as analytical score-category codes, not standard PHQ-9/GAD-7 total-score cutoffs.
