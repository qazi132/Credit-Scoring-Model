# 💳 Credit Scoring Model
### CodeAlpha Machine Learning Internship — Task 1

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange?style=for-the-badge&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-green?style=for-the-badge&logo=pandas)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge)

---

## 📌 Objective

Predict an individual's **creditworthiness** using past financial data. This model helps financial institutions assess the risk of lending money to a person based on their financial history.

---

## 📊 Dataset Features

| Feature | Description |
|---|---|
| `age` | Age of the individual |
| `income` | Annual income (USD) |
| `loan_amount` | Requested loan amount |
| `num_credit_lines` | Number of active credit lines |
| `debt_to_income` | Ratio of debt to income |
| `payment_history` | Payment history score (0–100) |
| `months_employed` | Total months employed |
| `num_defaults` | Number of past defaults |
| `loan_to_income` | Engineered: loan amount / income |
| `credit_score_proxy` | Engineered: composite credit score |

**Target:** `creditworthy` — 1 (Creditworthy) / 0 (Not Creditworthy)

---

## 🤖 Models Used

| Model | ROC-AUC | Accuracy |
|---|---|---|
| ✅ Logistic Regression | **0.9039** | 84% |
| 🌲 Decision Tree | 0.7493 | 75% |
| 🌳 Random Forest | 0.8744 | 84% |

> **Best Model: Logistic Regression** with ROC-AUC of 0.90

---

## 🧪 Evaluation Metrics

- **Precision** — How many predicted creditworthy are actually creditworthy
- **Recall** — How many actual creditworthy were correctly identified
- **F1-Score** — Harmonic mean of Precision and Recall
- **ROC-AUC** — Overall model discrimination ability

---

## 📁 Project Structure

```
CodeAlpha_CreditScoringModel/
│
├── task1_credit_scoring.py        # Main source code
├── task1_credit_scoring_results.png  # Output plots
└── README.md                      # Project documentation
```

---

## ⚙️ How to Run

**1. Clone the repository:**
```bash
git clone https://github.com/YOUR_USERNAME/CodeAlpha_CreditScoringModel
cd CodeAlpha_CreditScoringModel
```

**2. Install dependencies:**
```bash
pip install scikit-learn numpy pandas matplotlib
```

**3. Run the model:**
```bash
python task1_credit_scoring.py
```

---

## 📈 Results & Visualizations

The script generates:
- ✅ Confusion matrices for all 3 models
- ✅ ROC Curves comparing all models
- ✅ Feature importance chart (Random Forest)
- ✅ Full classification reports in terminal

---

## 🔍 Key Insights

- `payment_history` and `credit_score_proxy` are the **most important features**
- Logistic Regression performs surprisingly well due to the near-linear decision boundary
- Random Forest avoids overfitting with `n_estimators=100`
- Feature engineering (`loan_to_income`, `credit_score_proxy`) improved AUC by ~5%

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **Scikit-learn** — ML models & evaluation
- **Pandas / NumPy** — Data manipulation
- **Matplotlib** — Visualizations

---

## 👤 Author

**Your Name**
- LinkedIn: [your-linkedin](https://linkedin.com/in/your-profile)
- GitHub: [@your-username](https://github.com/your-username)

---

## 🏢 Internship

This project was completed as part of the **CodeAlpha Machine Learning Internship**.
🌐 [www.codealpha.tech](https://www.codealpha.tech)
