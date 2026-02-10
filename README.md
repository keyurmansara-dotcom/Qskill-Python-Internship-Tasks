# QSkill Python Internship – Completed Tasks

**Domain:** Python Development  
**Period:** 10 Jan 2026 – 10 Feb 2026  
**Deadline:** 10 Feb 2026  

---

## ✅ Task 1 — Data Analysis with Pandas & Matplotlib (Slab 1)

**File:** `task1/data_analysis.py`

### What it does
- Generates a realistic 200-row **Superstore Sales** dataset and saves it as `sales_data.csv`
- Loads the CSV with **Pandas** and performs:
  - Shape, data types, null-count inspection
  - Descriptive statistics (mean, std, min, max, quartiles)
  - Average sales grouped by category
  - Total profit grouped by region
  - Average customer rating per category
- Creates a **6-panel Matplotlib/Seaborn Dashboard** (`data_analysis_dashboard.png`):
  1. **Bar Chart** – Average Sales by Category
  2. **Bar Chart** – Total Profit by Region (green = profit, red = loss)
  3. **Scatter Plot** – Sales vs Profit with trend line (color per category)
  4. **Scatter Plot** – Discount % vs Profit (color intensity = Sales value)
  5. **Heatmap** – Avg Sales by Category × Region
  6. **Heatmap** – Avg Profit by Category × Region

### How to run
```bash
pip install pandas numpy matplotlib seaborn
cd task1
python3 data_analysis.py
```

### Key Insights
- Furniture has the highest average sales
- West region generates the most profit
- Higher discounts slightly reduce profit margins
- Electronics have the highest average customer rating

---

## ✅ Task 2 — Matrix Operations Tool with NumPy (Slab 1)

**File:** `task3/matrix_tool.py`

### What it does
An interactive command-line **Matrix Calculator** supporting:

| Operation | Description |
|---|---|
| Transpose | Flips rows and columns |
| Determinant | Scalar value, checks singularity |
| Inverse | A⁻¹, verified via A×A⁻¹ = I |
| Eigenvalues & Eigenvectors | Full decomposition |
| Trace | Sum of main diagonal |
| Rank | Matrix rank with full-rank check |
| Scalar Multiplication | k × A |
| Addition | A + B (same shape required) |
| Subtraction | A − B (same shape required) |
| Multiplication | A × B (A columns = B rows) |

**Features:**
- Robust input validation (dimensions, numeric values)
- Pretty-printed matrices with row/column labels
- Clear error messages for invalid operations
- Easy navigation menu

### How to run
```bash
pip install numpy
cd task3
python3 matrix_tool.py
```

---

## ✅ Task 3 — Flask Sentiment Analysis Web App (Slab 2)

**File:** `task5/sentiment_app.py`

### What it does
A full **Flask web application** that:
- Accepts user text input through a beautiful dark-themed UI
- Classifies sentiment as **Positive / Negative / Neutral**
- Displays:
  - **Polarity score** (–1.0 to +1.0)
  - **Subjectivity score** (0.0 to 1.0)
  - Animated progress bars for both scores
  - Detailed text interpretation
- Uses a **lexicon-based NLP engine** (VADER-inspired):
  - 100+ positive/negative word lexicons with intensity weights
  - Booster words (very, extremely, absolutely...)
  - Negation handling (not, never, don't...)
  - Sentence-level scoring with tanh normalization
- Quick-example buttons for instant testing
- Ctrl+Enter keyboard shortcut

### How to run
```bash
pip install flask
cd task5
python3 sentiment_app.py
# Open http://127.0.0.1:5000 in your browser
```

### API Endpoint
```
POST /analyze
Body: { "text": "Your text here" }
Response: { "sentiment": "Positive", "polarity": 0.964, "subjectivity": 0.875,
            "word_count": 9, "sentence_count": 1, "interpretation": "..." }
```

---

## Project Structure

```
qskill_tasks/
├── README.md
├── task1/
│   ├── data_analysis.py          ← Main script
│   ├── requirements.txt
│   └── data_analysis_dashboard.png  ← Generated on first run
├── task3/
│   ├── matrix_tool.py            ← Interactive CLI tool
│   └── requirements.txt
└── task5/
    ├── sentiment_app.py          ← Flask web app
    └── requirements.txt
```

---

*Submitted by: [Your Name] | QSkill Python Internship 2026*
