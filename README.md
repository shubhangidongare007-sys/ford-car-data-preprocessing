# Ford Car Data Preprocessing & EDA Pipeline

This repository contains a complete, automated end-to-end Data Preprocessing and Exploratory Data Analysis (EDA) pipeline built using Python. The project is designed to clean, analyze, and transform a raw used car dataset into a format ready for training Machine Learning models.

## 🚀 Key Features Implemented

- **Data Exploration (Q1-Q3):** Detailed checking of dataset structure, boundary rows, dimensions, data types, and custom descriptive statistical summaries.
- **Handling Inconsistencies (Q2):** Detection and safe elimination of duplicate rows and analysis of missing structures.
- **Visual Analytics (Q4-Q6):** 
  - Price, mileage, engine size, and manufacturing year trends visualized using **Histograms & KDE**.
  - Brand categorical frequency distributions plotted using **Count Plots**.
  - Feature interactions and dependencies extracted through an annotated **Correlation Heatmap**.
- **Feature Engineering (Q8-Q9):** Categorical text variables are transformed using **One-Hot Encoding** (avoiding the dummy variable trap) and numerical features are standardized using `StandardScaler`.
- **Integrated Preprocessing Pipeline (Q10):** A robust, single-function unified pipeline architecture execution to handle missing/dirty data and format custom separators automatically.

## 🛠️ Tech Stack & Dependencies

- **Language:** Python
- **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`

## 📂 File Architecture

```text
├── ford_car_dataset.csv     # Raw tabular used car vehicle records
├── aiml_assignment_18.py    # Main production source python code file
└── README.md                # Project documentation file (This file)
```

## 💻 How to Run the Project

1. Clone this repository to your local system.
2. Install the necessary packages using the terminal:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Run the complete pipeline script using:
   ```bash
   python aiml_assignment_18.py
   ```
