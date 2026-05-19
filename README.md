# BA_analysis
A repository for code, data, and GIS maps. All contents relates to the acoustic and seismic analysis of signals originating from the Barry Arm landslide, AK, as described in Chandler et al., 2026.



## (1) Data downloading locations
(1.1) Infrasound (BAEI) and seismic (BAT, BAE) waveform data are archived at the IRIS/EarthScope Data Management Center and are publicly available via the IRIS station finder (https://ds.iris.edu/mda/)

(1.2) Meteorological data from the BAE-M station are publicly available through the Alaska Division of Geological & Geophysical Surveys (DGGS) weather station network (https://dggs.alaska.gov/weatherstations/#8)

(1.3) LiDAR-derived elevation data and orthoimagery for upper Barry Arm used in this study are publicly available from the Alaska Division of Geological & Geophysical Surveys (Daanen et al., 2021; https://doi.org/10.14509/30589) and can be downloaded directly from the Alaska Elevation Portal (https://elevation.alaska.gov/#61.13594:-148.18428:11)

(1.4) Infrasound array processing was performed using the lts_array package (Bishop et al., 2020; https://github.com/uafgeotools/lts_array)

## (2) Data processing directions
(2.1) Download raw infrasound and seismic data (from location described in 1.1) using script "01_data_download". Download weather data (from location described in 1.2).

(2.2) Process the infrasound data and identify events using script "02_array_processing".
- **Code description:** This code processes the infrasound data into discrete measurements using the lts_array package described in 1.4.
              The processed data is then thresholded to identify events. All events have plots that can be output.
- **Note:** This code can take a long time, we suggest only processing up to a year at a time.
- **Input** for this code is the raw infrasound data downloaded in 2.1.
- **Output** for this code is an array of events with useful characteristics.

(2.3) Combine multiple event arrays and refine filtering using script "03_combine_and_filter".
- **Code description:** If you processed your data in chunks in step 2.2, this code allows you to combine all outputs from the previous step into one file.
              This code also allows the eliminateion of events due to full snow cover and the decreasing of back azimuth range if required.
- **Input** for this code is the processed data files from 2.2.
- **Output** of this code is a further processed and combined event data file.

(2.4) Manually review infrasound detected events using script "04_event_reviewer".
- **Code description:** This code allows you to manually review each event using infrasound and seismic waveforms and spectrograms. Can denote event quality
              and the status of seismometers for each event. Event quality should be jusdged on frequency signature, raw amplitude, noise level, and signal timing.
              Any identifiers can be used for quality and status but must be calibrated with script 05.
- **Input** for this code is the combined and filtered event data file from 2.3 and the raw infrasound and seismic data downloaded in 2.1.
- **Output** of this code is an event data file with attached quality and seismic recording identifiers.

(2.5) Extract rockfall trajectories from RAMMS output using script "05_extract_RAMMS_trajectory".
- **Code description:** This code extracts rockfall initiation point, end pint, and event length from the rockfall trajectories output by the RAMMS model.
- **Input** for this code is the BA_rockfall_Trajectories.shp file output by RAMMS.
- **Output** for this code is a rockfall event data file.

(2.6) Plot event analysis and weather data using script "06_analysis_and_plots".
- **Code description:** This code visualizes the data for analysis by combining event data, RAMMS trajectories, and weather data.
- **Input** for this code is the raw weather data from 2.1, the event data files from 2.4, and the RAMMS trajectories from 2.5.
- **Output** for this code are plots for analysis.
          
## (3) GIS
The GIS folder contins all data generated for this project. Can download lidar and ortho image described in 1.3. Slope and roughness can be extracted from the lidar DEM.\
**BA_boulders**: mapped boulders for RAMMS rock model using ortho image.\
**BA_sensors**: location of all sensors used in this project.\
**Back_azimuth_range**: bounds of the back azimuth range used in this project.\
**baz_markers**: periodic markers of back azimuth for reference.\
**channelized**: mapped areas that display primarily channelized topography.\
**cliffs**: mapped areas that display primarily bedrock cliffs. These are often rockfall source areas.\
**exact_landslide_extent**: bounds of the landslide investigated in this project.\
**mid-slope_shelves**: also reffered to as gentle benches, areas identified with low slope.\
**rockfall_source_60_o20**: polygons of areas with slope over 60 degrees, polygons were dissolved into eachother and any under 20m^2 were eliminated.\
**talus**: mapped areas that are primarily talus deposits.\
**talus_ground**: area denoted as coarse talus for use in RAMMS model.\
**veg_talus**: area denoted as vegetated talus for use in RAMMS model.\
**water_ground**: area denoted as water for use in RAMMS model.\

