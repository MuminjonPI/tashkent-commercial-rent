# Tashkent Commercial Rent — OLX.uz Dataset & Price Model

Predicting **monthly rent per m²** for commercial premises (offices, shops, warehouses, …) in Tashkent, Uzbekistan, from listings scraped from [OLX.uz](https://www.olx.uz/nedvizhimost/kommercheskie-pomeshcheniya/arenda/tashkent/).

The project covers the full pipeline: web scraping → cleaning → feature engineering → EDA → modeling.

---

## Results at a glance

| Model (5-fold cross-validation) | R² | Median error |
|---|---|---|
| Baseline (always predict the mean) | 0.000 | 40.5% |
| OLS (structured features) | 0.466 | 28.1% |
| Random Forest | 0.458 | 27.2% |
| Gradient Boosting | 0.485 | 26.8% |
| Ridge: title TF-IDF only | 0.503 | 25.5% |
| Ridge: title TF-IDF + structured features | 0.556 | 24.9% |
| **Stack: Gradient Boosting + Ridge text prediction (final)** | **0.578** | **23.3%** |

- Errors are measured out-of-sample; *median error* = half of the predicted prices per m² are within this % of the listed price.
- OLS, Random Forest and Gradient Boosting perform almost the same → the limit is the **information in the data**, not the algorithm.
- Adding the **ad titles** (TF-IDF on character n-grams) gave the biggest gain (+~7 R² points), because titles contain street, landmark and building names — i.e. **location within the district**.
- **Stacking** (the Ridge title model's out-of-fold prediction used as a feature by Gradient Boosting) added another +0.02 R². See [Model improvements](#model-improvements).

---

## Data

| | |
|---|---|
| Source | OLX.uz → Недвижимость → Коммерческие помещения → **Аренда** → Ташкент |
| Collected | 24–25 Nov 2026 (listing dates 25 Oct – 25 Nov 2026) |
| Raw ads | 4,899 unique rent ads (OLX showed ~8,100 in total) |
| After cleaning | **3,385 unique properties**, 30 columns |
| Currency | USD (`?currency=UYE`) |

**Clean data summary**

| | median | 25%–75% | range |
|---|---|---|---|
| USD per m² / month | 15.0 | 10 – 22 | 2 – 52.4 |
| Total USD / month | 2,520 | 1,200 – 7,000 | 45 – 375,000 |
| Area, m² | 176 | 74 – 503 | 6 – 20,000 |

> These are **asking prices** from ads, not signed contracts.

### Data availability
- **The scraped data is not included in this repository.** The ad titles, URLs and prices of individual listings are the sellers' content on OLX.uz, so only code, notebooks and aggregated results are published.
- Published: [`data/district_summary.csv`](data/district_summary.csv), the number of properties and the 25% / median / 75% USD per m² per district (built at the end of `03_eda.ipynb`). It contains no titles, URLs or single ads.
- The notebooks are published **without outputs that show individual ads** (titles, URLs, ad IDs, single-ad rows). Plots, row counts and summary tables are kept.
- To reproduce the dataset, run the scraper `olx_rent_usd.py` (see [How to run](#how-to-run)). Results will differ, because listings change every day.
- **Scrape responsibly:** keep the built-in 2–4 s delay between requests, keep the volume low (one run, not repeated runs), don't redistribute the scraped ads, and respect [OLX.uz's terms of use](https://www.olx.uz/). Check them before scraping.

---

## Pipeline

### 1. Scraping (`olx_rent_usd.py`)
- `requests` + `BeautifulSoup`, 2–4 s delay between pages.
- OLX caps one search at 25 pages (~1,000–1,200 ads) and repeating a URL returns the same ads, so the scraper runs **52 different searches** (4 sort orders × 13 type settings) and de-duplicates by ad ID.
- Note: OLX's "property type" URL filter does not actually filter results, so property type is derived from the titles instead.

### 2. Cleaning (`notebooks/02_clean.ipynb`) — 4,899 → 3,385 rows

| Step | Rule | Rows left |
|---|---|---|
| Area fix | "Сегодня в 04:35" + "200 м²" had been read as 35,200 m² → repaired | 4,899 |
| 1 | Junk: price < $1, area < 5 m² or > 20,000 m² | 4,857 |
| 2 | Hourly / daily / event rentals (почасов, посуточ, мероприят, kunlik …) | 4,840 |
| 3 | Price unit split from the histogram valley: ≤ $60 = per m², ≥ $150 = monthly total, $60–150 ambiguous (1.3%) dropped | 4,776 |
| 4–5 | Converted to `usd_per_m2` and `usd_total`; validated (converted per-m² ads fall on the same band as totals) | 4,776 |
| 6 | Outliers: 1% / 99% of log(usd_per_m2) | 4,691 |
| 7 | "From X to Y m²" range listings (area not defined) | 4,654 |
| 8 | Agent reposts: same district + price per m² + area → one row, count kept as `n_listings` | 3,465 |
| 9 | "Юридический адрес" ads (legal-address services, not space) | 3,442 |
| 10 | Price per m² < $2 ("1 у.е." placeholders, land) | 3,400 |
| 11 | Ads outside Tashkent city (Yangiyul, Pskent, Keles, Zangiota, Kibray district) | 3,395 |
| 12 | Open land, yards, parking lots (not premises) | 3,389 |
| 13 | One cabinet / coworking seat priced against a whole floor (кабинет/коворкинг, ≥ 50 m², < $5/m²) | **3,385** |

Rules 11–13 (notebook steps 13–15) came from the error analysis of the model, see [Model improvements](#model-improvements).

Removing reposts matters: the same property was often advertised by many agents (up to 13 ads), which would otherwise leak between train and test folds.

### 3. Features (`notebooks/03_eda.ipynb`)
- `log_area`, `district` (Uzbek Latin names)
- Ad flags: `quoted_per_m2`, `negotiable`, `n_listings`, `days_listed`
- Title keywords (Russian + Uzbek): `is_office`, `is_warehouse`, `is_shop`, `is_food`, `is_industrial`, `is_basement`, `is_whole_building`, `business_centre`, `road_front`, `near_metro`, `furnished`, `renovated`, `urgent`
- Target: `log_usd_per_m2` (log10)

### 4. Modeling (`notebooks/04_model.ipynb`)
OLS (statsmodels, robust HC3 errors) for interpretation; Random Forest, Gradient Boosting, Ridge + TF-IDF and a stacked model (scikit-learn pipelines) compared with 5-fold CV, plus an error analysis of the worst predictions. Final model (the stack) saved as `final_model.joblib`. The model file is **not in the repository** (its TF-IDF vocabulary is built from ad titles); running `04_model.ipynb` on your own scrape rebuilds it.

Using the saved model:
```python
import joblib, pandas as pd
model = joblib.load("final_model.joblib")
# columns: title, district, log_area, quoted_per_m2, negotiable, is_whole_building, n_listings, days_listed,
#          is_office, is_warehouse, is_shop, is_food, is_industrial, is_basement, near_metro, road_front,
#          furnished, renovated, business_centre, urgent   (True/False as 1.0/0.0)
usd_per_m2 = 10 ** model.predict(new_ads)
```

---

## Key findings

**Median rent per m² by district (USD / month)**, full table with counts and quartiles in [`data/district_summary.csv`](data/district_summary.csv)

| Bektemir | Sergeli | Uchtepa | Olmazor | Chilonzor | Yashnobod | Yunusobod | Mirzo Ulug'bek | Yakkasaroy | Shayxontohur | Mirobod |
|---|---|---|---|---|---|---|---|---|---|---|
| 5.0 | 6.4 | 9.5 | 10.0 | 12.9 | 14.2 | 15.0 | 16.7 | 17.3 | 20.0 | 20.1 |

In the CSV, `usd_per_m2_p25` and `usd_per_m2_p75` are the 25th and 75th percentiles: the middle half of a district's properties fall between them.

About a **4× gap** between the outskirts and the centre — but boxes overlap a lot: most variation is *within* districts.

**OLS effects** (holding everything else equal; compared with a generic space in Yunusobod; R² = 0.48 in-sample)

| Raises price per m² | | Lowers price per m² | |
|---|---|---|---|
| Business centre | +43% | Warehouse | −44% |
| Mirobod | +26% | Bektemir / Uchtepa / Sergeli | −31% to −34% |
| Road front / 1st line | +24% | Industrial | −30% |
| Shayxontohur | +20% | Basement | −30% |
| Yakkasaroy | +10% | 10× larger area | −21% |
| Negotiable price | +9% | Olmazor | −19% |
| Renovated | +8% | Chilonzor | −11% |

- `quoted_per_m2` is **not significant** once type and size are controlled → the per-m² vs total conversion introduced no bias.
- Not significant: office, near metro, furnished, urgent.
- `days_listed` is negative, but OLX shows the date of the last *bump*, so it likely reflects promotion behaviour rather than demand.

**Words in titles** (word-level Ridge, for interpretation)
- Higher price: *класса / класс* (A-class), *Nest One*, *Infinity*, *Tashkent City*, *Пирамит*, *Алайский*, *Чехова*, *Шевченко*, *Бабура*, *премиум*, *терраса*, *под ресторан*.
- Lower price: *Карасу*, *ТТЗ*, *Жомий*, *Бектемир*, *цех*, *база*, Uzbek-language wording (*joy*, *xona*, *ijaraga*), and generic "аренду помещения".

---

## Model improvements

Work done after the first model (all in `04_model.ipynb`, Steps 7–10; same 5-fold split, `random_state=0`).

**1. Error analysis.** The 30 ads with the largest out-of-fold error were checked by hand: 5 price-unit mistakes, 8 wrong areas (price of one office or cabinet, area of the whole building), 5 not a normal city rent (outside Tashkent, open land, coworking, rent-or-sale), and 12 genuine but unusual ads. 24 of the 30 were *cheaper* than predicted. Three content-based cleaning rules were added (15 ads, cleaning rules 11–13 above).
A price-only rule (raise the $2/m² floor to $3) would have removed half of the worst errors, but it was **not** applied: many of those ads are real cheap warehouses, and removing them would flatter the score without improving the model.

**2. Model changes** (3,385 rows)

| Model | R² | Median error |
|---|---|---|
| Ridge: title TF-IDF + structured (previous final) | 0.556 | 24.9% |
| Ridge: char + word TF-IDF + structured | 0.560 | 24.4% |
| Ridge: TF-IDF + structured + `location` (metro / landmark from title) | 0.564 | 24.4% |
| Stack: GB + Ridge(char + word + location) | 0.578 | 23.5% |
| Ridge: multilingual sentence embeddings + structured | 0.511 | 25.6% |
| Ridge: char TF-IDF + embeddings + structured | 0.515 | 25.7% |
| Stack: GB + Ridge(char TF-IDF + embeddings) | 0.540 | 25.7% |
| **Stack: GB + Ridge text prediction (new final)** | **0.578** | **23.3%** |

- **Stacking** works best: Gradient Boosting gets the structured features plus the Ridge title model's prediction, made out-of-fold inside every training fold (`StackingRegressor(cv=5)`), so no ad sees its own price.
- **Word + character TF-IDF** and a **`location` feature** (74 places: metro stations, landmarks, Ц-blocks and quarters, found in 29% of titles) each help the Ridge model a little, but add nothing inside the stack, because the character n-grams already catch these names. The simpler stack was kept.
- **Sentence embeddings** (`paraphrase-multilingual-MiniLM-L12-v2`) did **worse** than character TF-IDF and even hurt it when combined. They capture the general meaning of a title, but prices here depend on exact names (Nest One, Ц-1, Oybek). This step is optional and off by default (`RUN_EMBEDDINGS = False`, extras in `requirements-embeddings.txt`).
- The hand labels of the 30 worst ads name individual listings, so they are kept in a local file (`data/error_labels.csv`) that is not published; the notebook runs without it.
- The cleaning changed the data (3,400 → 3,385), so the old 0.545 is not directly comparable; on the same 3,385 rows the previous model scores 0.556.

---

## Limitations
- Asking prices, not transaction prices.
- Only title, area, district and price are scraped — no floor, condition, photos or exact coordinates. Title text partly substitutes for location.
- ~60% coverage of the listings visible on OLX at scrape time; one snapshot in time.
- Keyword flags are rule-based and imperfect (≈50% of titles contain no property type).

## Possible next steps
- Scrape ad detail pages (description, floor, condition, map location).
- Repeat scraping monthly to track price changes.
- Tune the final model with GridSearchCV.

---

## Project structure

```
tashkent-commercial-rent/
├── olx_rent_usd.py              # scraper (USD, 4 sorts × 13 type settings, area fix)
├── requirements.txt             # pinned packages
├── requirements-embeddings.txt  # optional extras for 04_model Step 9d
├── LICENSE                      # MIT license (code and notebooks)
├── data/
│   └── district_summary.csv     # aggregated per-district table (the only data file published)
└── notebooks/
    ├── 01_explore.ipynb         # first look at the raw data, area bug, price/area plots
    ├── 02_clean.ipynb           # cleaning steps 0–15 → rent_clean.csv
    ├── 03_eda.ipynb             # EDA + title keyword features → rent_features.csv, district_summary.csv
    └── 04_model.ipynb           # OLS, RF, GB, TF-IDF Ridge, error analysis, stacking, final model
```

Created locally when you run the pipeline (not in the repository): `data/rent_usd.csv` (raw scrape), `rent_usd_fixed.csv`, `rent_clean.csv`, `rent_features.csv`, `final_model.joblib`, and optionally `data/title_embeddings.npz` and `data/error_labels.csv`.

Run the notebooks in order 01 → 04; each one reads the file the previous one saved.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt   # Python 3.14

python olx_rent_usd.py --out data/rent_usd.csv     # scrape (~1–2 h, 2–4 s delay between pages)
```
Then run the notebooks in order (01 → 04).

Optional (sentence embeddings, 04_model Step 9d): install `requirements-embeddings.txt` and set `RUN_EMBEDDINGS = True`.

## License
The code and notebooks are released under the MIT License. The scraped data is not included in this repository.

## Author
Muminjon Khayitboev
