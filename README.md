# Threat persistence and predictive monitoring in global cultural heritage conservation

Private research archive · Working title · Unpublished manuscript

## Project overview

Which threats recur in conservation reports, and how much of that structure helps predict a new entry? This project links successive UNESCO State of Conservation (SOC) reports, measures co-occurrence and time-ordered associations, and evaluates forecasts under limited review budgets. An English register provides an independent test of the persistence pattern.

The UNESCO series includes 2,949 reports on 461 cultural properties, 2,265 eligible pairs and 1,844 eligible triples. Each step links consecutive reports with coded factor lists one to three years apart. A blank list remains missing. A gap without a report contributes no negative observation. All 13 observable primary categories enter description. The 11 forecast targets met the early support rule in [the category map](publication_archive/figure_source_data/study_design/category_map.csv).

| Task | Eligible index categories | Positive outcome in the next list |
|---|---|---|
| A · addition | Absent | Recorded |
| B · status | All 11 | Recorded |
| C · persistence | Present | Recorded |

## Repository structure

| Location | Contents |
|---|---|
| [scripts](scripts) and [tables](tables) | Original data preparation, network summaries, benchmark and monitoring code |
| [data](data) and [results](results) | World Heritage inventory, base map, temporal matrices and two initial fitted pipelines |
| [benchmark](benchmark) | 15 validation candidates, 21 test configurations, timing, paired contrasts, random forest and DTNP estimators |
| [autonomous_exploration](autonomous_exploration) | [31 test configurations](autonomous_exploration/final_model_comparison.csv), rolling comparisons, [selection record](autonomous_exploration/results/lock.json), status models and review budgets |
| [final_manuscript_experiments](final_manuscript_experiments) | Explanations, associations, [candidate displays](final_manuscript_experiments/figures), [statistical tables](final_manuscript_experiments/tables) and the [English series](final_manuscript_experiments/external_validation) |
| [publication_archive](publication_archive) | Portable plotting, state-rate and score scripts, [figure data index](publication_archive/figure_data_index.csv), [thematic data](publication_archive/figure_source_data) and feature order |

The 31 include the 21 earlier configurations. Budget comparisons and ablations use the same test candidates. Phase-specific figure numbers identify alternatives for editing. No final journal display set has been chosen.

## Data sources and reuse

Snapshots were obtained on **13 December 2026**. [Inventory and map request URLs](results/sources.tsv) and [English layer URLs and fields](final_manuscript_experiments/external_validation/official_sources.csv) describe the extracts.

* [UNESCO World Heritage Centre, SOC](https://whc.unesco.org/en/soc/?action=list&sitescategory=1) and [factors](https://whc.unesco.org/en/factors/). The cultural workbook was `WH-SOC-20261213-16-49.xlsx`. A separate redistribution grant for that export and its official label text could not be established under the [Centre's terms](https://whc.unesco.org/en/disclaimer/). The workbook, literal label dictionary, linked report rows, site-specific SOC maps, row-level feature and attribution arrays, and keyed forecasts remain in the local archive. Historical attributes include [Liverpool](https://whc.unesco.org/en/list/1150/) and [Dresden](https://whc.unesco.org/en/list/1156/).
* [UNESCO DataHub, World Heritage List whc001](https://data.unesco.org/explore/assets/whc001/export/), © UNESCO. The CSV selects attributes, standardises names, joins multi-valued fields and separates coordinates. This extract retains [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep attribution and share adaptations of the covered data alike.
* [Natural Earth 1:110m land](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-land/) is a [public-domain](https://www.naturalearthdata.com/about/terms-of-use/) reference layer. Points represent properties, without boundary information.
* [Historic England Open Data Hub](https://opendata-historicengland.hub.arcgis.com/), Heritage at Risk 2016–2026 and the contemporary National Heritage List for England scheduled-monument layer. Selected attributes, harmonised column names, membership panel and derived tables follow the [Open Data Hub terms](https://historicengland.org.uk/terms/website-terms-conditions/open-data-hub/) and [OGL v3](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). © Historic England 2026. Contains Ordnance Survey data © Crown copyright and database right 2026. Retain the attribution and pass this requirement on in any sublicence. Layers change over time. No endorsement is implied.

## Environment

The experiments used Linux, Python 3.11.8, seed 42 and CPU execution. [Core versions](results/versions.txt), [benchmark versions](benchmark/results/versions.txt) and [feature order](publication_archive/configs/feature_order.json) are preserved. For portable plots or score checks use Python 3.11 or 3.12 with the packages in `publication_archive/requirements.txt`. A new environment is optional. The portable scripts need no model downloads.

## Reproduction

Run these commands from the repository root. The first four tasks can use the included data. They do not train models.

**1. Descriptive statistics**

```bash
python publication_archive/state_rates.py
```

This uses per-category counts and the full English panel. With the local pair and triple files it also checks SOC denominators. The matrices in `results/` retain each era separately.

**2. Recalculate forecast performance**

```bash
python publication_archive/recalculate.py
```

The repository uses [score frequencies](publication_archive/figure_source_data/model_comparison/score_frequencies.csv.gz). Each task, model, target and distinct probability has a count and an event count. These preserve ties and support AP, AUROC, F1 at the stored fitting-prevalence threshold, and Brier score. There are no property keys or report links. The local edition reads the keyed forecasts directly and also exports curve coordinates and per-target review yields. The two editions use the same scoring function. Property-weighted intervals and within-report ranks require the local keys. Their original estimates remain in the tables.

**3. Redraw selected figures**

```bash
python publication_archive/plot_figures.py Figure7
python publication_archive/plot_figures.py Figure5 --panel 2 --format pdf
python publication_archive/plot_figures.py B2 --out editorial
```

The plotting command lists available identifiers with `--help`. Use `--font`, `--scale`, `--dpi` or `--panel` in axes creation order. Edit palettes and layout in [plotting](publication_archive/plotting). The shared version of Figure5 uses unlinked feature-value frequencies, so the jitter order can differ. The two SOC site maps (Fig2 and Figure2) need the local files. Figure7 and the second axes of Figure5 were redrawn on Windows from the local archive. Full retraining and every shared plotting route were outside this archive check.

**4. Rebuild the independent English cohort**

```bash
python publication_archive/england.py --rebuild
```

This checks all 16,789 rows against the retained English panel, reconstructs the evaluation labels and exports the frequency and copy-state predictions. The original English logistic run persisted nine comparison rows across three methods, including three logistic summaries. The three historical logistic probability vectors and fitted objects were never written. An explicit future `--refit` produces separately named regenerated probabilities from the same design and compares them with the retained summaries. It was not run during archiving.

**5. Full rerun with authorised SOC inputs**

Work in a **fresh separate Linux directory**. Copy only the project Python sources and requirements, create the data folders and restore `data/whc001.csv`, `data/land.geojson`, the authorised workbook and `data/factor_dictionary.csv`. The latter maps `factor,short_name,secondary_id,label` to exact English factor names from the [official filters](https://whc.unesco.org/en/factors/). The full local source contains the historical crosswalk. The shareable loader requires the dictionary as a file. A current export may differ from the study snapshot. Keep the saved locks and output tables outside the rerun directory to prevent a false resume.

Use [benchmark requirements](requirements_benchmark.txt) and [tabular requirements](requirements_tabular.txt) with a CPU build of PyTorch. TabICLv2 uses the public [classification checkpoint](https://huggingface.co/jingang/TabICL/tree/main) `tabicl-classifier-v2-20260212.ckpt`. Archived scores need no weights. Restore the English raw folder and source register before the final stage.

```bash
python run_all.py
python run_benchmark.py --stage all
python autonomous_exploration/run.py describe develop evaluate report
python final_manuscript_experiments/scripts/run.py external associations explain tables draw
python publication_archive/export_sources.py
```

The selection stages use earlier outcomes. Development origins were 2005, 2008 and 2011. The benchmark validation anchors were 2010–2013. The final fitting anchors end in 2013 with outcomes through 2016. Evaluation anchors run from 2017 through 2023 with follow-up through 2026. The primary benchmark and the later locked comparisons have different feature histories. See [selection criteria](benchmark/results/selection.json) and [rolling results](autonomous_exploration/exploration_results.csv). Archive-only checks did not execute this training sequence.

## Main scientific findings

* Persistence across coded lists was 92.66%. Following a presence and one omission, 19.79% reappeared, compared with 2.44% after two omissions. The latter comparison is unadjusted.
* Only 94 of 4,512 eligible addition opportunities were positive. DTNP changed macro AP by −0.00254 versus its random forest backbone (95% interval −0.02017 to 0.00954). Dynamic network features gave no stable improvement. Sharing history across targets improved macro AP over separate regressions by 0.02507 (0.00326 to 0.05781). Further transition shrinkage had uncertain benefit.
* Reserving one of three review slots for a low-frequency target raised rare hits from 10 to 15 and reduced total hits from 61 to 58 at 1,725 reviews. These are retrospective coverage estimates.
* In England, 95.93% of annual registrations persisted. Copying current status achieved AUROC 0.9923 for next status. New entry remained difficult to predict. There were only five immediate returns.

## Limitations

SOC is a reactive monitoring process. Documentation depends on selection, follow-up, prior issues and coding practice. Recorded categories cannot establish damage or recovery. Sparse targets can dominate macro AP. The temporal holdout had been inspected before the subsequent exploratory comparisons. England replicates a pattern in a distinct register, with survivor selection from currently listed monuments and known scheduling dates. It provides no estimate of the UNESCO model's external accuracy.

## Data and code availability

This private repository includes author-generated statistics, threshold counts, fitted study models, plotting sources, permitted inventory and GIS extracts, and research code. The complete historical study resides in the local archive subject to source terms. Code for generating private writing drafts, intermediate model caches, third-party weights and SOC microdata are excluded. Load serialized estimators only from a trusted copy made with compatible versions.

## Citation and licence

Use the working title above and the repository revision when referring to these materials. No paper DOI or publication status has been assigned. A licence for the research code remains to be determined. Third-party terms continue to apply independently.
