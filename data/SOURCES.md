# Data sources

Written by `src/download.py`. One entry per cached download in `data/raw/`.

| Key | Version | Retrieved | File | URL |
|---|---|---|---|---|
| dem_3dep | USGS 3DEP 1 arc-second, 'current' staged tiles | 2026-12-18 | `dem_3dep_1as.tif` | https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/{tile}/USGS_1_{tile}.tif |
| nlcd | Annual NLCD Collection 1.1, Land Cover 2024 (CONUS) | 2026-12-18 | `nlcd_2024_clip.tif` | https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCov_2024_CU_C1V1.zip |
| osm_places | 2026-12-18T08:34:20Z | 2026-12-18 | `osm_places.json` | https://maps.mail.ru/osm/tools/overpass/api/interpreter |
| osm_power_lines | 2026-12-18T07:25:51Z | 2026-12-18 | `osm_power_lines.json` | https://maps.mail.ru/osm/tools/overpass/api/interpreter |
| osm_roads | 2026-12-18T07:27:47Z | 2026-12-18 | `osm_roads.json` | https://overpass-api.de/api/interpreter |
| osm_substations | 2026-12-18T07:25:51Z | 2026-12-18 | `osm_substations.json` | https://overpass-api.de/api/interpreter |
| padus | PAD-US, USGS GAP 'Protection Status by GAP Status Code' feature service (version not stated in service metadata) | 2026-12-18 | `padus_gap_status.geojson` | https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services/PADUS_Protection_Status_by_GAP_Status_Code/FeatureServer/0 |
| tiger_counties | TIGER/Line 2024 | 2026-12-18 | `tl_2024_us_county.zip` | https://www2.census.gov/geo/tiger/TIGER2024/COUNTY/tl_2024_us_county.zip |
| uspvdb | USPVDB ver. 4.0 (April 2026) | 2026-12-18 | `uspvdb_v4_0_20260414.zip` | https://www.sciencebase.gov/catalog/file/get/6671c479d34e84915adb7536?f=__disk__ed%2F7b%2F9c%2Fed7b9ce6abb1fc8430fbfe830f8ee58e870c6af3 |

## Notes

- **dem_3dep**: tiles: `['n37w108', 'n37w107', 'n37w106', 'n37w105', 'n38w108', 'n38w107', 'n38w106', 'n38w105', 'n39w108', 'n39w107', 'n39w106', 'n39w105']`
- **nlcd**: member: `Annual_NLCD_LndCov_2024_CU_C1V1.tif`; note: `study-area window clipped from the cached CONUS GeoTIFF inside the zip`
- **osm_places**: query: `[out:json][timeout:300];node["place"~"^(city|town|village)$"](36.85836,-107.31499,38.59332,-104.96038);out body;`; elements: `41`
- **osm_power_lines**: query: `[out:json][timeout:300];way["power"="line"](36.85836,-107.31499,38.59332,-104.96038);out body geom;`; elements: `284`
- **osm_roads**: query: `[out:json][timeout:300];way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential)$"](36.85836,-107.31499,38.59332,-104.96038);out tags geom;`; elements: `15879`
- **osm_substations**: query: `[out:json][timeout:300];nwr["power"="substation"](36.85836,-107.31499,38.59332,-104.96038);out tags geom;`; elements: `85`
- **padus**: landing: `https://www.arcgis.com/home/item.html?id=98fce3fb0c8241ce8847e9f7d0d212e9`; note: `all features intersecting the study-area bounding box`
- **uspvdb**: landing: `https://www.sciencebase.gov/catalog/item/6671c479d34e84915adb7536`

## Reference document (not processed as data)

MISO *Transmission Cost Estimation Guide*: **not retrieved**. No current edition was publicly downloadable, and the filed MTEP21 copy at https://interchange.puc.texas.gov/Documents/53601_1_1208306.PDF returned HTTP 403. All cost values in `config/costs.yaml` are therefore marked `assumption`.

OpenStreetMap data © OpenStreetMap contributors, available under the ODbL.
