# Data Sources — RTE Load Forecast

1. **RTE éCO2mix (ODRÉ API)**
   - Dataset: `eco2mix-national-tr` (real-time national electricity load & forecasts)
   - Target column: `consommation` (MW)
   - Official benchmark (NOT a model feature): `prevision_j1`, `prevision_j`
   - Frequency: 15-minute readings, resampled to hourly (`Europe/Paris`)

2. **Open-Meteo Weather API**
   - Variables: `temperature_2m`, `wind_speed_100m`, `shortwave_radiation`, `cloud_cover`, `relative_humidity_2m`
   - Coordinates (Paris, France reference): `latitude=48.8566`, `longitude=2.3522`
   - Frequency: Hourly (`Europe/Paris`)

3. **French Public Holidays API**
   - Endpoint: `https://calendrier.api.gouv.fr/jours-feries/metropole/{year}.json`
   - Derived column: `is_holiday` (`"0"` or `"1"`)

## Frozen Snapshot Provenance
- File: `data/raw/eco2mix_meteo_snapshot.csv`
- SHA-256: `<filled after running inspection script>`