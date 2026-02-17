# User Profiling and Segmentation (Python)

## Project overview
This project builds **data-driven user segments** to support advertising and marketing decisions. Using a user profile dataset (demographics + online behaviour + ad interaction), the notebook performs:

- Exploratory Data Analysis (EDA) of demographics, engagement, and ad performance signals  
- Feature preprocessing (scaling numeric features and encoding categorical features)  
- KMeans clustering to create audience segments  
- Segment profiling to translate clusters into **actionable marketing personas**  

## Aim
Identify distinct groups of users with similar behaviour and ad responsiveness to improve targeting efficiency and campaign performance.

## Objectives
- Understand audience composition (age, gender, income, device usage)
- Analyse engagement and ad response patterns (CTR, conversion rate, interaction time)
- Choose a reasonable number of clusters using elbow and silhouette analysis
- Profile clusters and convert findings into marketing actions

## Dataset
The dataset used is **`user_profiles_for_ads.csv`** and can be downloaded via the tutorial reference below.

> Note: This repository does not include the dataset file. Please download it from the tutorial source and place it in a local `data/` folder if you want to run the script.

## How to run
### Option A: Notebook (recommended)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run:
   - `notebooks/user_profiling_segmentation.ipynb`

### Option B: Script
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the script:
   ```bash
   python src/user_profiling_segmentation.py
   ```

## Outputs
The notebook generates charts such as:
- Distributions of online time, engagement, CTR and conversion rates  
- Elbow curve and silhouette score to guide clustering choice  
- Segment size chart and a heatmap of segment averages  

## Business impact
Segmentation supports:
- **More efficient budget allocation** (focus spend on higher-response segments)
- **More relevant creatives** (tailor messaging to engagement patterns)
- **Better campaign timing** (weekday vs weekend activity differences)
- **Improved conversion outcomes** by targeting users more likely to respond

## Credits / Reference
This project was inspired by and references the following tutorial:

- AmanX AI — *User Profiling and Segmentation using Python* (dataset and tutorial):  
  https://amanxai.com/2024/02/26/user-profiling-and-segmentation-using-python/

## License
For learning and portfolio use.
