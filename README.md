# Subpixel impervious surface area across the contiguous U.S. (CONUS)

## Overview
This repository contains data and code related to the estimation of subpixel percent 
impervious surface area (%ISA) across the contiguous United States (CONUS), covering
the %ISA data production pipeline, accuracy assessment, and analyses of ISA 
spatiotemporal patterns and changes.

The dataset will be made publicly available upon paper publication.

The current repository is mainly for peer review purposes. 

## Code Explanation
The repository contains the scripts, auxiliary data and 
statistical results related to the CONUS %ISA dataset generation and ISA analysis.

```text
subpixel-isa-us/
├── data/           # Auxiliary datasets for the production generation
├── pythoncode/     # Core scripts for data processing, analysis and visualization
├── results/        # Statistical results for accuracy assessment, analysis and visualization
├── LICENSE         # License file
└── README.md       # Project documentation
```

The _**data**_ folder contains the auxiliary datasets used for data processing and analysis:
- **_high_resolution_land_cover_**: High-resolution land cover datasets (Chesapeake Bay and EnviroAtlas) used as training samples
- **_shapefile_**: CONUS boundary and ARD grid shapefiles
- **_census_**: Census population centers, house construction and housing price index data
- **_socio_economic_**: State-, MSA- and county-level population, income and GDP data

The _**pythoncode**_ folder contains the main code for data processing, analysis and visualization, written with Python 3.10 and Google Earth Engine.
- **_high_resolution_land_cover_process_**: Process high-resolution land cover datasets as training sample
- **_model_training_**: Train the U-Net model for %ISA estimation
- **_conus_isa_production_**: Generate the CONUS %ISA product on HPC environment
- **_post_processing_**: Post-processing the original %ISA estimation results to generate the final %ISA product
- **_accuracy_assessment_**: Accuracy assessment of %ISA estimation and IS change detection
- **_conus_isa_analysis_**: Analyze the spatial and temporal patterns of %ISA and its changes
- **_conus_isa_financial_crisis_resilience_**: Analyze the reduction and recovery of %ISA 
- **_conus_isa_centroid_**: Analyze the centroid shift of %ISA
- **_pop_centroid_analysis_**: Calculate annual state and CONUS population centers
- **_conus_isa_socio_economic_**: Analyze the %ISA changes with socio-economic metrics changes
- **_util_function_**: Utility functions used across different scripts
- **_gee_app_**: Google Earth Engine app for visualizing the %ISA product: https://gers.users.earthengine.app/view/conus-isa

The _**results**_ folder contains the statistical results supporting the accuracy assessment and ISA change analyses:
- **_accuracy_assessment_**: Reference sample interpretation and accuracy assessment results for %ISA (pre-2000 and post-2000) and IS change detection, including bootstrapping-based uncertainty estimates
- **_is_centroid_**: Annual IS centroid locations at CONUS, state and MSA levels
- **_isp_change_stats_**: Aggregation results of IS area change statistics at CONUS, state (49 states) and MSA (377 MSAs, M1 only) levels for 1988-2020 (32 annual pairs). These statistics are aggregated from pixel-level IS change analysis and bias-adjusted with weighted regression, providing IS area, counts and areas of six change types (stable natural, stable IS, expansion, intensification, decline and reversal), and 95% confidence intervals
  - **_conus_level_**: CONUS-level adjusted statistics, change type counts and histogram summary arrays
  - **_state_level_**: State-level adjusted statistics (CSV)
  - **_msa_level_**: MSA-level adjusted statistics (CSV)
  - **_reduction_window_sensitivity_**: Sensitivity of CONUS-level IS reduction and recovery percentages to window length (1-6 years) and pre-crisis window position

## Contact
For questions or further information, please contact:
- Falu Hong (faluhong@uconn.edu)
- Zhe Zhu (zhe@uconn.edu)
