// =====================================================================
// Mesopotamian Marshes — Surface Water & Climate Analysis, 1984–2003
// IGS Dissertation — JRC Global Surface Water + CHIRPS rainfall
// =====================================================================
//
// HOW TO USE:
//   1. Open https://code.earthengine.google.com
//   2. Paste this whole file into a new script
//   3. Click Run. Three Tasks will appear in the Tasks tab on the right.
//   4. Click "Run" on each Task and accept the default Drive folder
//      (or change `EXPORT_FOLDER` below). Exports take 5–20 minutes.
//   5. Download from your Google Drive once tasks finish, then drop the
//      CSVs and GeoTIFFs in your /igs folder.
//
// WHAT IT EXPORTS:
//   - marsh_water_yearly.csv         Annual permanent + seasonal water
//                                    area (km²) for the full AOI and
//                                    each of the three subregions
//                                    (Hawizeh / Central / Hammar),
//                                    1984–2003.
//   - marsh_climate_yearly.csv       Annual rainfall (mm) and mean temp
//                                    over the basin, 1984–2003 (CHIRPS
//                                    + ERA5).
//   - marsh_extent_1984.tif          Snapshot mosaic ~1984 (1984–1986).
//   - marsh_extent_1994.tif          Snapshot mosaic ~1993–1995.
//   - marsh_extent_2002.tif          Snapshot mosaic ~2000–2003.
//   - marsh_occurrence_baseline.tif  Long-term JRC occurrence (clipped).
//
// METHODOLOGICAL NOTES (revised on supervisor advice):
//   - We use JRC processed water classifications (GSW1_4) rather than
//     deriving MNDWI from raw Landsat. This gives consistent,
//     pre-validated water/non-water labels at 30 m, 1984–present, with
//     known QC handling of cloud and SLC-off gaps.
//   - "Permanent water" = pixel labelled water in ≥ 9 of the months it
//     was observed in that year (JRC YearlyHistory class 3).
//   - "Seasonal water" = JRC YearlyHistory class 2.
//   - We treat permanent + seasonal as the marsh footprint for the year
//     and report both separately in the CSV so either can be used.
// =====================================================================

// -----------------------------
// Parameters
// -----------------------------
var START_YEAR    = 1984;
var END_YEAR      = 2003;
var EXPORT_FOLDER = 'igs_dissertation';

// Snapshot windows (inclusive, on each end). Tweak if you want.
var SNAPSHOTS = {
  '1984': [1984, 1986],
  '1994': [1993, 1995],
  '2002': [2000, 2003]
};

// -----------------------------
// AOI: full marsh region + subregions
// -----------------------------
// Bounding-box approximations consistent with Albarakat, Lakshmi &
// Tucker (2018) and the proposal's stated extent (46.4–48.0 E,
// 30.5–32.2 N). Refine with a published shapefile if you have one
// (e.g. Ramsar Hawizeh boundary), but these are defensible defaults.
var fullAOI = ee.Geometry.Rectangle([46.0, 30.4, 48.5, 32.5]);

var hawizeh = ee.Geometry.Rectangle([47.30, 31.20, 47.95, 31.85]);
var central = ee.Geometry.Rectangle([46.65, 30.90, 47.40, 31.40]);
var hammar  = ee.Geometry.Rectangle([46.55, 30.55, 47.65, 31.00]);

var subregions = ee.FeatureCollection([
  ee.Feature(fullAOI,  {name: 'Full_AOI'}),
  ee.Feature(hawizeh,  {name: 'Hawizeh'}),
  ee.Feature(central,  {name: 'Central'}),
  ee.Feature(hammar,   {name: 'Hammar'})
]);

Map.centerObject(fullAOI, 8);
Map.addLayer(fullAOI, {color: 'black'},   'Full AOI', false);
Map.addLayer(hawizeh, {color: 'red'},     'Hawizeh',  false);
Map.addLayer(central, {color: 'orange'},  'Central',  false);
Map.addLayer(hammar,  {color: 'purple'},  'Hammar',   false);

// -----------------------------
// Datasets
// -----------------------------
var GSW_OCC    = ee.Image('JRC/GSW1_4/GlobalSurfaceWater');
var GSW_YEARLY = ee.ImageCollection('JRC/GSW1_4/YearlyHistory');
// Class values in YearlyHistory:
//   0 = no data, 1 = not water, 2 = seasonal water, 3 = permanent water

var CHIRPS = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY');
var ERA5   = ee.ImageCollection('ECMWF/ERA5/MONTHLY');

// Visualise long-term occurrence so you can see the marshes
var occurrence = GSW_OCC.select('occurrence').clip(fullAOI);
Map.addLayer(
  occurrence,
  {min: 0, max: 100, palette: ['white', 'lightblue', 'blue', 'darkblue']},
  'JRC water occurrence (1984–2021)'
);

// -----------------------------
// Per-year water area, per region
// -----------------------------
function yearlyAreaForYear(year) {
  year = ee.Number(year);
  var img = GSW_YEARLY
    .filter(ee.Filter.eq('year', year))
    .first();

  // Pixel area in km² (constant across reasonable lat range; we use the
  // built-in pixelArea image and convert to km²)
  var pixelKm2 = ee.Image.pixelArea().divide(1e6);

  var permMask = img.eq(3).selfMask();
  var seasMask = img.eq(2).selfMask();

  var permArea = permMask.multiply(pixelKm2).rename('perm_km2');
  var seasArea = seasMask.multiply(pixelKm2).rename('seas_km2');
  var stack    = permArea.addBands(seasArea);

  var perRegion = stack.reduceRegions({
    collection: subregions,
    reducer: ee.Reducer.sum(),
    scale: 30,
    tileScale: 4
  });

  return perRegion.map(function(f) {
    return f.set({
      year:        year,
      perm_km2:    f.get('perm_km2'),
      seas_km2:    f.get('seas_km2'),
      total_km2:   ee.Number(f.get('perm_km2')).add(ee.Number(f.get('seas_km2')))
    });
  });
}

var years = ee.List.sequence(START_YEAR, END_YEAR);
var yearlyByRegion = ee.FeatureCollection(
  years.map(yearlyAreaForYear)
).flatten();

// Drop heavy geometries to keep the CSV tidy
yearlyByRegion = yearlyByRegion.map(function(f) {
  return ee.Feature(null, {
    year:      f.get('year'),
    region:    f.get('name'),
    perm_km2:  f.get('perm_km2'),
    seas_km2:  f.get('seas_km2'),
    total_km2: f.get('total_km2')
  });
});

print('Yearly water area (first 8 rows):', yearlyByRegion.limit(8));

Export.table.toDrive({
  collection:      yearlyByRegion,
  description:     'marsh_water_yearly',
  folder:          EXPORT_FOLDER,
  fileNamePrefix:  'marsh_water_yearly',
  fileFormat:      'CSV',
  selectors:       ['year', 'region', 'perm_km2', 'seas_km2', 'total_km2']
});

// -----------------------------
// Snapshot mosaics (mode of yearly classifications)
// -----------------------------
function snapshot(label, range) {
  var imgs = GSW_YEARLY
    .filter(ee.Filter.calendarRange(range[0], range[1], 'year'));
  // Use mode across the window to suppress single-year noise / no-data
  var mode = imgs.reduce(ee.Reducer.mode()).rename('class')
                 .clip(fullAOI);
  Map.addLayer(
    mode,
    {min: 0, max: 3, palette: ['black', 'white', '#88c4ff', '#0033aa']},
    'Snapshot ' + label,
    false
  );
  Export.image.toDrive({
    image:           mode.toUint8(),
    description:     'marsh_extent_' + label,
    folder:          EXPORT_FOLDER,
    fileNamePrefix:  'marsh_extent_' + label,
    region:          fullAOI,
    scale:           30,
    maxPixels:       1e10,
    crs:             'EPSG:4326'
  });
}

Object.keys(SNAPSHOTS).forEach(function(k) { snapshot(k, SNAPSHOTS[k]); });

// Also export the long-term occurrence baseline for the methodology figure
Export.image.toDrive({
  image:           occurrence.toUint8(),
  description:     'marsh_occurrence_baseline',
  folder:          EXPORT_FOLDER,
  fileNamePrefix:  'marsh_occurrence_baseline',
  region:          fullAOI,
  scale:           30,
  maxPixels:       1e10,
  crs:             'EPSG:4326'
});

// -----------------------------
// JRC transition layer (Option 2)
// -----------------------------
// Pre-computed by the JRC team across 1984–2021 (Pekel et al. 2016).
// Each pixel is classified by its trajectory: permanent, lost permanent,
// lost seasonal, new permanent, new seasonal, transitions between
// classes, etc. See Pekel et al. 2016 Table S2 for the value list.
var transition = GSW_OCC.select('transition').clip(fullAOI);

Map.addLayer(
  transition,
  {min: 0, max: 10,
   palette: ['black','0033aa','7eaadc','cb181d','9ecae1',
             '74c476','fb6a4a','225ea8','fdae6b','dadaeb','fee5d9']},
  'JRC transition (1984–2021)'
);

Export.image.toDrive({
  image:           transition.toUint8(),
  description:     'marsh_transition',
  folder:          EXPORT_FOLDER,
  fileNamePrefix:  'marsh_transition',
  region:          fullAOI,
  scale:           30,
  maxPixels:       1e10,
  crs:             'EPSG:4326'
});

// -----------------------------
// Annual climate over the basin (CHIRPS rainfall, ERA5 temperature)
// -----------------------------
function climateForYear(year) {
  year = ee.Number(year);
  var start = ee.Date.fromYMD(year, 1, 1);
  var end   = start.advance(1, 'year');

  // Annual total precipitation (mm)
  var precip = CHIRPS.filterDate(start, end).sum();
  var meanPrecip = precip.reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: fullAOI,
    scale: 5000,
    maxPixels: 1e9
  }).get('precipitation');

  // Mean 2 m air temperature (°C)
  var tmean = ERA5.filterDate(start, end).select('mean_2m_air_temperature').mean();
  var meanT = tmean.reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: fullAOI,
    scale: 25000,
    maxPixels: 1e9
  }).get('mean_2m_air_temperature');

  return ee.Feature(null, {
    year: year,
    annual_precip_mm:    meanPrecip,
    mean_temp_K:         meanT,
    mean_temp_C:         ee.Number(meanT).subtract(273.15)
  });
}

var climateAnnual = ee.FeatureCollection(years.map(climateForYear));
print('Climate annual:', climateAnnual);

Export.table.toDrive({
  collection:     climateAnnual,
  description:    'marsh_climate_yearly',
  folder:         EXPORT_FOLDER,
  fileNamePrefix: 'marsh_climate_yearly',
  fileFormat:     'CSV',
  selectors:      ['year', 'annual_precip_mm', 'mean_temp_C']
});

// -----------------------------
// Quick-look chart in the Console
// -----------------------------
var chart = ui.Chart.feature.groups({
  features: yearlyByRegion,
  xProperty: 'year',
  yProperty: 'total_km2',
  seriesProperty: 'region'
}).setOptions({
  title:  'Annual water area by subregion, 1984–2003 (JRC GSW)',
  hAxis:  {title: 'Year', format: '####'},
  vAxis:  {title: 'Water area (km²)'},
  lineWidth: 2,
  pointSize: 4
});
print(chart);
