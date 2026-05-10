# 👥 HR Attrition Prediction

A Machine Learning web app that predicts whether an employee is likely to leave the company, built with **Streamlit** and deployed on **Streamlit Cloud**.

## 🔗 Live Demo
> _Add your Streamlit Cloud link here after deployment_

---

## 📌 Problem Statement
Employee attrition is a critical issue for organizations. This project builds a classification model to predict whether an employee will leave (**Yes/No**) based on features like Age, Salary, Job Role, Satisfaction scores, and more.

## 🧠 Models Trained
| Model | Accuracy |
|-------|----------|
| Gradient Boosting | 88.1% ✅ Best |
| XGBoost | 87.1% |
| SVM | 87.4% |
| Random Forest | 87.1% |
| Logistic Regression | 76.2% |
| Decision Tree | 81.0% |
| KNN | 64.3% |

**Best Model: Gradient Boosting** (highest accuracy + precision)

## 📁 Project Structure
```
hr-attrition-app/
├── app.py                    # Streamlit web app
├── train_and_save_model.py   # Script to train & save model
├── attrition_model.pkl       # Saved trained model
├── requirements.txt          # Python dependencies
├── .gitignore
└── README.md
```

## 🚀 Run Locally
```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/hr-attrition-app.git
cd hr-attrition-app

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train and save model (first time only)
python train_and_save_model.py

# 4. Launch the app
streamlit run app.py
```

## 🌐 Deploy on Streamlit Cloud
1. Push this repo to GitHub
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Click **New App** → select your repo → set `app.py` as the main file
4. Click **Deploy**

## 🛠️ Tech Stack
- Python, Pandas, NumPy
- Scikit-learn, XGBoost, Joblib
- Streamlit
- IBM HR Analytics Dataset
