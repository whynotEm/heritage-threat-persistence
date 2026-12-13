# Level 2 independent cohort replication

We retained 16,789 of 20,006 current statutory entries. Scheduling dates were missing for 2,949 and fell in 2016 or later for 268. Annual linkages cover 2016–2026. The number registered fell from 2,093 to 1,761. There were 580 additional scheduled-monument features after the first feature for an identifier and year. Across snapshots 112 annual scheduled identifiers were absent from the current list. These are counts of identifier-years.

Next-year registration was observed in 18,130/18,899 (95.93%) following registration and 437/148,991 (0.29%) following non-registration. Return after 10 occurred in 5/751 (0.67%) versus 361/133,544 (0.27%) after 00. The difference was 0.395 percentage points (95% monument-weighted interval -0.036 to 1.033). Only 5 returns informed the first estimate.

For 2023–2025 indices, copying current status gave next-state AUROC 0.9923. Logistic AUROC was 0.9926 for the overall state, 0.4880 for entry and 0.6036 for retention. Entry AP was 0.00154 at prevalence 0.00158. The entry score supplied little useful discrimination.

| Task | Model | Rows | Events | Rate | AP | AUROC | Brier |
|---|---|---|---|---|---|---|---|
| A | Training frequency | 45,067 | 71 | 0.158% | 0.00158 | 0.5000 | 0.001576 |
| A | Copy current state | 45,067 | 71 | 0.158% | 0.00158 | 0.5000 | 0.001575 |
| A | Logistic | 45,067 | 71 | 0.158% | 0.00154 | 0.4880 | 0.001576 |
| B | Training frequency | 50,367 | 5,279 | 10.481% | 0.10481 | 0.5000 | 0.093893 |
| B | Copy current state | 50,367 | 5,279 | 10.481% | 0.97084 | 0.9923 | 0.003236 |
| B | Logistic | 50,367 | 5,279 | 10.481% | 0.97524 | 0.9926 | 0.003294 |
| C | Training frequency | 5,300 | 5,208 | 98.264% | 0.98264 | 0.5000 | 0.017887 |
| C | Copy current state | 5,300 | 5,208 | 98.264% | 0.98264 | 0.5000 | 0.017358 |
| C | Logistic | 5,300 | 5,208 | 98.264% | 0.98639 | 0.6036 | 0.017852 |

A is entry, B next status, C retention. One unit is a monument-year. We fitted on 2017–2021 indices and evaluated 2023–2025 indices with next-year outcomes. Earlier years supply prior histories. Models were independent of the UNESCO fits. The persistent reporting pattern and the contrast in task difficulty recurred. Evidence for immediate return was inconclusive. The annual register does not permit testing shared threat-category learning or category-level review coverage.

The cohort conditions on membership in today's national list and a dated pre-2016 designation. It omits subsequently delisted monuments and undated records. Non-registration represents absence from the public scheduled-monument layer. Assessments and changes to identifiers can alter observed histories. These estimates concern registration, with no transfer of the UNESCO model.

© Historic England 2026. Contains Ordnance Survey data © Crown copyright and database right 2026. [Historic England terms](https://historicengland.org.uk/terms/website-terms-conditions/open-data-hub/).
