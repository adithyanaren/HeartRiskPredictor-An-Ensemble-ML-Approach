# 🫀 Heart Disease Risk Prediction

This project applies Machine Learning models to predict heart disease risk using a clinical dataset.
Models include **Logistic Regression**, **Random Forest**, **XGBoost**, and a **Voting Ensemble**, all achieving high accuracy and balanced performance.

---
<img width="481" height="660" alt="image" src="https://github.com/user-attachments/assets/5436a502-17ae-4ea4-86d8-c4fc33f2528d" />
<img width="940" height="583" alt="image" src="https://github.com/user-attachments/assets/99da3af1-1f4a-44d7-99e5-3dd4032845f9" />



## 📂 Project Structure

<img width="507" height="680" alt="image" src="https://github.com/user-attachments/assets/d5f78da6-9a5c-44d3-86f3-4b11916d5c6c" />

```
data/
 └── heart_disease_risk_dataset_earlymed.csv   # Input dataset

models/
 ├── logreg_pipe.pkl   # Logistic Regression pipeline
 ├── rf_pipe.pkl       # Random Forest pipeline
 └── xgb_pipe.pkl      # XGBoost pipeline

notebooks/
 └── MLclean.ipynb      # Exploratory analysis notebook

src/
 └── ML final ec2 - script.py   # Main training & evaluation script

requirements.txt                 # Dependencies
README.md                        # Project documentation
.gitignore                       # Files to ignore (e.g., large .pkl files)
```

---

## ⚙️ Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/adithyanaren/heart-disease-prediction.git
   cd heart-disease-prediction
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate      # On Windows
   source venv/bin/activate   # On Mac/Linux
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ Usage

Run the training & evaluation script:

```bash
python "src/ML final ec2 - script.py"
```

This will:

* Load the dataset
* Train Logistic Regression, Random Forest, XGBoost, and Voting Ensemble models
* Print evaluation metrics (accuracy, classification report, confusion matrix)

---

## 📊 Results

| Model               | Accuracy (%) |
| ------------------- | ------------ |
| Logistic Regression | 99.16%       |
| Random Forest       | 99.20%       |
| XGBoost             | 99.22%       |
| Voting Ensemble     | 99.29%       |

✅ All models achieve above **99% accuracy**, with strong precision, recall, and F1 scores.

---

## 🧰 Pre-trained Models

If you want to skip retraining, the pre-trained model pipelines are available in the `models/` folder:

```python
import joblib
model = joblib.load("models/logreg_pipe.pkl")
```

---

## 📌 Requirements

* Python 3.8+
* pandas
* numpy
* scikit-learn
* xgboost
* matplotlib
* seaborn
* joblib

---

## 👨‍💻 Author

**Adithya Naren** ([GitHub @adithyanaren](https://github.com/adithyanaren))
Feel free to explore my other repositories or connect via GitHub!
