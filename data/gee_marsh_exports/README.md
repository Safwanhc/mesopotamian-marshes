# GEE marsh exports

All files in this folder were exported from Google Earth Engine using the script in /scripts/. They are the satellite-derived inputs to the dissertation's Chapter 6 analysis.

| File | What it is | Source dataset |
|---|---|---|
| marsh_water_yearly.csv | Annual water area (km²), per subregion, 1984–2003 | JRC Global Surface Water yearly history v1.4 (Pekel et al., 2016) |
| marsh_climate_yearly.csv | Annual rainfall and mean 2 m air temperature for the marsh AOI, 1984–2003 | CHIRPS daily precipitation (Funk et al., 2015) + ERA5 monthly temp (Hersbach et al., 2020) |
| marsh_extent_1984.tif | Mode-mosaic raster of JRC water classification, 1984–86 baseline window | JRC Global Surface Water |
| marsh_extent_1994.tif | Mode-mosaic raster, 1993–95 midpoint window | JRC Global Surface Water |
| marsh_extent_2002.tif | Mode-mosaic raster, 2000–03 endpoint window | JRC Global Surface Water |
| marsh_occurrence_baseline.tif | Long-term water occurrence (1984–2021), used as background for Figure 1 | JRC Global Surface Water |
| marsh_transition.tif | JRC pre-computed transition layer (Figure 9) | JRC Global Surface Water v1.4 transition band |

