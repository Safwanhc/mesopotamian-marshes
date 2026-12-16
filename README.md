# Mesopotamian Marshes: Separating Climate and Human Drivers of Wetland Loss (1984-2003)

Satellite and time-series analysis testing whether the collapse of Iraq's Mesopotamian Marshes was driven by climate or by human control of water: upstream dams and deliberate drainage.

![Marsh water extent at three snapshots: 1984-86, 1993-95 and 2000-03](figures/marsh_three_snapshots.png)

## Key findings

- **The marshes lost about 42.5% of their average water area** between 1984-88 and 1999-2003 (3,907 km² to 2,247 km²).
- **Loss was highly uneven.** The Central Marshes lost 76% and Hammar lost 63%, while Hawizeh, which has a separate water supply from Iran, held up until the Karkheh Dam opened in 2001.
- **Climate does not explain it.** Rainfall over the marshes *rose* significantly over the same period (+35%, Mann-Kendall p = 0.009). Warming of about 1 °C would raise evaporation by roughly 3-5%, far too little to explain the loss.
- **The pattern fits human control of water flow:**
  - Turkey's dam capacity rose 209% (50.5 to 156.0 km³), led by the Atatürk Dam.
  - Iraq's irrigated area stayed flat while its non-agricultural water withdrawal rose nearly eight-fold, consistent with diversion through the post-1991 drainage canals.
  - The worst-hit marshes are the ones those canals targeted.

| Subregion | 1984-88 mean (km²) | 1999-2003 mean (km²) | Change | Sen's slope (km²/yr) | Mann-Kendall p |
|---|---|---|---|---|---|
| Full marsh area | 3,907 | 2,247 | -42.5% | -90.2 | 0.495 |
| Hawizeh | 727 | 501 | -31% | -9.8 | 0.677 |
| Central | 533 | 127 | -76% | -20.9 | 0.041 * |
| Hammar | 966 | 358 | -63% | -33.8 | 0.150 |

**Where water was lost:** red shows areas that were water in 1984-86 and dry by 2000-03.

![Pixel-by-pixel surface-water change, 1984-86 vs 2000-03](figures/loss_stable_gain_map.png)

**Annual water area by subregion,** with major dam completions marked:

![Annual marsh water area 1984-2003 with dam completions](figures/marsh_water_area_timeseries.png)

## Question

> What climatic and land/water-use factors drove hydrological change in the Mesopotamian Marshes between 1984 and 2003, and what can the data say about the role of deliberate state action?

The project treats climate, upstream dam building and Iraqi drainage as competing explanations, and tests each against the same data instead of assuming one.

## Data

| Dataset | Use | Source |
|---|---|---|
| JRC Global Surface Water v1.4 (Yearly History) | Annual marsh water extent from Landsat | Pekel et al. (2016), via Google Earth Engine |
| CHIRPS | Marsh-region rainfall | Funk et al. (2015) |
| ERA5 | Marsh-region air temperature | Hersbach et al. (2020) |
| CRU TS v4 | Country-level rainfall and temperature | World Bank Climate Knowledge Portal |
| World Bank Open Data | Population, land use, agriculture, GDP | 11 indicators for Iraq, Turkey, Syria, Iran |
| FAO AQUASTAT | Irrigation area, water withdrawal, dam capacity | FAO |

## Methods

1. **Remote sensing (Google Earth Engine, Python)**
   - Filtered JRC yearly water classifications to 1984-2003.
   - Calculated permanent and seasonal water area each year for the full marsh area and three subregions (Hawizeh, Central, Hammar).
   - Built multi-year mode mosaics for three snapshots (1984-86, 1993-95, 2000-03) to reduce noise from sparse early Landsat coverage.
   - Ran a pixel-by-pixel comparison to map where water was lost, gained or stable.
2. **Trend analysis (Python)**
   - Ran Mann-Kendall tests and Sen's slope estimates on every annual series.
   - Checked lag-1 autocorrelation to confirm the trend tests were reliable.
   - Compared five-year means (1984-88, 1994-98, 1999-2003) against the satellite snapshots.
3. **Basin comparison**
   - Compared population, water demand, irrigation, climate and dam capacity across the four basin countries.
   - Reconciled dam completion dates against AQUASTAT's capacity records.

## Repository structure

```
├── scripts/
│   ├── gee_marshes_analysis.js   # Google Earth Engine: water area, climate and snapshot exports
│   └── build_figures.py          # Python: loads all data, runs trend statistics, makes figures and tables
├── data/
│   ├── gee_marsh_exports/        # Earth Engine outputs (yearly water area, climate, snapshot rasters)
│   ├── world_bank/               # World Bank Open Data indicator CSVs
│   ├── AQUASTAT Dissemination System.csv
│   ├── dams_timeline.csv         # Major dam completions, compiled from Partow (2001) and ICOLD
│   └── iran/iraq/syria/turkey.xlsx  # CRU TS country climate (World Bank Climate Knowledge Portal)
├── figures/                      # Maps and charts
├── tables/                       # Trend statistics and loss/gain tables
└── requirements.txt
```

## How to run

**1. Satellite data (optional, outputs already included in `data/gee_marsh_exports/`)**
Open the [Earth Engine Code Editor](https://code.earthengine.google.com), paste in `scripts/gee_marshes_analysis.js`, click Run, then run each export task. Files are saved to Google Drive.

**2. Analysis and figures**
```bash
pip install -r requirements.txt
python scripts/build_figures.py
```
Run from the repository root. Figures are written to `figures/` and tables to `tables/`. Years where JRC returns no observations (1988, 1997) are excluded from the trend statistics automatically.

## Limitations

These are open limitations of the analysis, which the next steps below address.

- **Upstream catchment inputs weren't modelled directly.** The marshes depend mainly on river inflow from Turkey, Syria and Iran, not local rain. This project shows that the climate-only explanation fails, but it does not measure how much of the loss came from each dam or canal. That would need a basin-scale hydrological model.
- **Early satellite coverage is sparse.** Before 1990 there are few cloud-free Landsat scenes, so some years under-report water. 1988 and 1997 return zero water everywhere, which is physically impossible, so they are excluded. The 42.5% figure should be read as a lower bound, and the pixel-by-pixel figures (up to 95% loss in Central) as an upper bound.
- **Country statistics are coarse.** World Bank and AQUASTAT data cover whole countries, not just the river basin, and many AQUASTAT series are interpolated between a few survey years. For example, Iraq's irrigated area is held constant for the whole period, likely due to missing reports during sanctions. These series show direction and rough size, not precise values.
- **Attribution is structural, not quantitative.** The evidence shows which explanations are consistent with the data. It cannot prove intent or assign exact shares to each driver.

## Possible extensions

- [ ] Add upstream river discharge and dam regulation data (for example the Global Dam Watch degree-of-regulation index) to test catchment inputs directly
- [ ] Extend the analysis past 2003 using the continued JRC record to track the post-2003 reflooding and the longer-term effect of the Karkheh Dam
- [ ] Build a simple water-balance model linking upstream inflow, evaporation and marsh extent
- [ ] Add an interactive map of water change by year

## Skills demonstrated

Python · JavaScript (Google Earth Engine) · remote sensing · geospatial analysis · non-parametric trend statistics (Mann-Kendall, Sen's slope) · time-series analysis · data cleaning across multiple sources · data visualisation · checking data quality and limitations

## Author

**Safwan Haque**, BSc Geography and Environmental Science with Spatial Data Science, King's College London (2026)
[LinkedIn](https://www.linkedin.com/in/safwanhc/)

*Based on my undergraduate dissertation (Independent Geographical Study), supervised by Prof. Mark Mulligan.*
