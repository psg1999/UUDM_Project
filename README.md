# UUDM: Universal Urban Downscaling Model

Code of the models in the paper *From Urban Scaling Laws to Learnable Spatial Mechanisms: Universal Urban Downscaling
with Meta-Learning Framework*. The Universal Urban Downscaling Model (UUDM) estimates the sub-district values of an urban
indicator from its district values. One model is trained for all indicators, and its estimates always add up to the
district values.

![Graphical abstract](Graphical_Abstract.png)

- **Study area**: Seoul, 25 districts (gu) and 422 sub-districts (dong)
- **Tasks**: 518 indicators in 13 categories; one task is the downscaling of one indicator
- **Auxiliary data**: 90 raster layers of land category, zoning, land-use status, terrain height and land price
- **Experiments**: five-fold cross-validation over the indicators (RQ1) and leave-one-domain-out, in which a whole
  category is held out (RQ2)

## Method

**Support phase.** A small U-Net extracts a feature vector from each raster layer, and the channel weight network turns
these vectors into one weight for each layer. For every indicator, the channel weight network is adapted with five
gradient steps that reduce the error of the reconstructed *district* shares (first-order MAML with a learned step size).
Sub-district values are not used, so the adaptation works in the same way for an indicator that has never been seen.

**Query phase.** A second U-Net processes the map of the district values together with the weighted raster layers. The
result is combined with embeddings of the districts and sub-districts and with the raster profile of each sub-district
into one score for each sub-district. A softmax within each district turns the scores into shares, which are multiplied
by the district value.

The adapted weights enter the query phase without interruption of the gradient, so the support phase is trained through
the accuracy of the downscaling. The model has 26.4 million parameters.

| Module in the paper | Code (`model/uudm.py`) |
|---|---|
| Channel feature network | `support_features` |
| Channel weight network | `support_head.importance_net` |
| District reconstruction head | `support_head.gu_reconstruction` |
| Learned step size of the inner loop | `log_inner_lr` |
| Query U-Net and spatial features | `query_network.distribution_unet`, `query_network.spatial_features` |
| Embeddings, pattern score network, allocation head | `query_network.*_embeddings`, `query_network.pattern_matcher`, `query_network.distribution_head` |

## Repository

```
model/
├── uudm.py            UUDM
├── metalearning.py    Meta-Learning baseline
├── DLbased.py         U-Net
├── MLbased.py         random forest, support vector regression
├── statistical.py     spatial regression, ratio interpolation
├── rulebased.py       uniform distribution, population-weighted distribution, dasymetric mapping
└── common.py          data, splits, accuracy measures and training loop, used by all models
data/
└── indicators.csv     the 518 indicators: column, label and category
```

The repository contains the code of the models, including their training and evaluation. The data are not included; see
[Data](#data).

## Usage

```bash
git clone https://github.com/psg1999/UUDM_Project.git
cd UUDM_Project
pip install -r requirements.txt
cd model

# UUDM: all five folds (RQ1), all 14 held-out categories (RQ2), or one of them
python uudm.py --experiment rq1 --seed 42
python uudm.py --experiment rq2 --seed 42
python uudm.py --experiment rq2 --category electricity --seed 42

# baselines
python metalearning.py --experiment rq1
python DLbased.py --experiment rq1
python MLbased.py --model random_forest --experiment rq1            # or support_vector_regression
python statistical.py --model spatial_regression --experiment rq1   # or ratio_interpolation
python rulebased.py --model dasymetric --experiment rq1             # or uniform, population_weighted
```

Every run prints R², MSE, MAE and WAPE of the test indicators. `--output <folder>` saves the estimates and the weights of
the neural models. UUDM, Meta-Learning, U-Net and the random forest were run with the seeds 42, 43 and 44; the other
models give the same result in every run.

On one NVIDIA GeForce RTX 3060 Laptop GPU, UUDM takes about 20 minutes for a fold and 46 minutes for a held-out category
(Meta-Learning 18 and 43, U-Net 7 and 17). `--device cpu` works but is much slower.

## Data

All source data are open data and can be obtained from the following providers.

| Category (number of indicators) | Source | Period |
|---|---|---|
| Citizen living data (201), single-person households (24) | "10 groups of interest" dataset, Seoul Metropolitan Government with SK Telecom, [Seoul Open Data Plaza](https://data.seoul.go.kr) | October 2022 |
| Temporal de facto population (112) | Seoul de facto population by sub-district, Seoul Metropolitan Government with KT, Seoul Open Data Plaza | November 2022 |
| De facto population by age and gender (29) | as above | October 2022 |
| Foreign residents (6) | Seoul de facto population of long- and short-term foreign residents, Seoul Open Data Plaza | October 2022 |
| Total population (24) | Resident registration population by sex and five-year age group, [Ministry of the Interior and Safety](https://jumin.mois.go.kr) | October 2022 |
| Basic living recipients (11) | [Seoul Statistics](https://data.seoul.go.kr) | 2022 |
| Business establishments (15), employees (15) | Census on Establishments, Seoul Statistics | 2022 |
| Public transport (12) | Public transport origin–destination data, [Seoul TOPIS](https://topis.seoul.go.kr) | November 2022 |
| Public bicycles (16) | Seoul public bicycle rental records, Seoul Open Data Plaza | 1 and 5 November 2022 |
| Vehicle registrations (29) | Vehicle registrations by fuel, use and type, Seoul Open Data Plaza | April 2022 |
| Energy: electricity (12), gas (12) | Building energy use by parcel and month, Building HUB, [Ministry of Land, Infrastructure and Transport](https://www.hub.go.kr) | January–December 2024 |
| Raster layers | Land characteristics data by parcel, Ministry of Land, Infrastructure and Transport, [VWorld](https://www.vworld.kr) | 2022 |

The models read the following files from `data/`:

- **`subdistrict_stat.geojson`**: 422 sub-districts (WGS 84) with the properties `adm_cd2` (10-digit code), `sgg` (5-digit
  code of the district) and `X1`–`X518`. `indicators.csv` gives the Korean label and the category of each column. In the
  labels, sex is 1 (male) or 2 (female), and age is the first year of the age group.
- **`district_stat.geojson`**: 25 districts with `sgg` and `X1`–`X518`. A district value is the sum of its sub-districts.
- **`raster_layers/`**: 90 greyscale PNG maps, one for each class of land category (24, file names starting with `A11`),
  zoning (16, `A16`), land-use status (43, `A18`) and terrain height (6, `A20`), and one of the official land price
  (`land_price.png`). In a class map, the parcels of the class are red, all other parcels light grey and the background
  white, before the conversion to greyscale. Each image has to cover the longitude/latitude extent of the districts; it
  is resized to 64 × 64 cells.
- **`land_use_areas.csv`** (only for dasymetric mapping): one row for each sub-district with its code (`subdistrict`),
  its area (`total`) and the area of each of the 89 classes, in km². The class columns are named like the PNG files.

The order of the raster layers follows the file names, so other file names give slightly different results. The scaling
of the indicators to a city total of 10,000, the maps of the district values, the masks and the raster profiles of the
sub-districts are computed in `common.py`. The input of the models has 91 channels: the 90 layers and one channel that is
always zero.

## Settings

| | Cross-validation (RQ1) | Leave-one-domain-out (RQ2) |
|---|---|---|
| Training, validation, test tasks | 351–352, 63, 103–104 | all others; one category; one category |
| Epochs | 50 | 100 |
| Tasks for each update (UUDM, Meta-Learning) | 16 | 32 (two batches of 16) |
| Learning rate | halved after 5 epochs without a lower validation loss | fixed |
| Reported epoch | highest validation R² | last (Appendix B: highest validation R²) |

UUDM and the Meta-Learning baseline use Adam with a learning rate of 10⁻³ (10⁻⁵ for the channel feature and channel
weight networks), a weight decay of 10⁻⁴ and gradient clipping at 1.0; five inner steps with an initial step size of 1.0;
and a weight of 0.3 for the support loss. The U-Net uses Adam with a learning rate of 10⁻³ and batches of 16 in both
experiments. In RQ2, the validation category is public transport, or public bicycles when public transport is held out.

## Results

Values are on a scale on which each indicator sums to 10,000 over Seoul.

**Cross-validation (RQ1)**, mean ± standard deviation across the five folds:

| Model | R² | MSE | MAE | WAPE (%) |
|---|---|---|---|---|
| Uniform distribution | 0.152 ± 0.012 | 575.90 | 12.014 | 50.7 |
| Population-weighted distribution | 0.193 ± 0.015 | 548.34 | 10.716 | 45.2 |
| Dasymetric mapping | 0.229 ± 0.109 | 514.01 | 10.458 | 44.1 |
| Spatial regression | 0.153 ± 0.012 | 574.94 | 12.002 | 50.6 |
| Ratio interpolation | 0.395 ± 0.029 | 411.73 | 9.368 | 39.5 |
| Random forest | 0.724 ± 0.033 | 186.88 | 5.246 | 22.1 |
| Support vector regression | 0.445 ± 0.017 | 374.95 | 10.346 | 43.7 |
| U-Net | 0.806 ± 0.038 | 129.22 | 5.352 | 22.6 |
| Meta-Learning | 0.818 ± 0.024 | 122.02 | 4.595 | 19.4 |
| **UUDM** | **0.842 ± 0.019** | **106.06** | **4.157** | **17.5** |

**Leave-one-domain-out (RQ2)**, means over the 14 evaluation sets (electricity and gas consumption are held out
separately); ± is the standard deviation across the three seeds:

| Model | R² | MSE | MAE | WAPE (%) |
|---|---|---|---|---|
| Uniform distribution | 0.169 | 997.1 | 13.85 | 58.4 |
| Population-weighted distribution (13 sets) | 0.213 | 1,066.3 | 13.29 | 56.1 |
| Dasymetric mapping | 0.239 | 684.3 | 11.41 | 48.2 |
| Spatial regression | 0.171 | 994.9 | 13.82 | 58.3 |
| Ratio interpolation | 0.351 | 790.6 | 11.52 | 48.6 |
| Random forest | 0.574 ± 0.002 | 578.1 | 9.31 | 39.3 |
| Support vector regression | 0.374 | 748.2 | 12.11 | 51.1 |
| U-Net | 0.629 ± 0.007 | **510.6** | 8.61 | 36.3 |
| Meta-Learning | 0.612 ± 0.014 | 596.0 | 8.41 | 35.5 |
| **UUDM** | **0.645 ± 0.007** | 552.1 | **8.19** | **34.6** |

The accuracy for a new category depends on how similar it is to the training indicators. In the nine categories most
similar to them, UUDM reaches an R² between 0.77 and 0.96, whereas gas consumption (0.02), vehicle registrations (0.22)
and foreign residents (0.31) are allocated poorly. The advantage of UUDM over the Meta-Learning baseline is
statistically significant in both experiments; the advantage over the U-Net is significant in RQ1 but not in RQ2.
