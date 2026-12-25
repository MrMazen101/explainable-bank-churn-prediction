# Explainable Bank Churn Prediction

Predicts the probability that a bank customer will leave, using a calibrated stacking ensemble
with SHAP and LIME explanations. Built for the AMIT Ramadan AI Challenge. **Test ROC AUC: 0.869.**

- [Project write-up and results](Bank_Churn_Project/main/README.md)
- [Training notebook](Bank_Churn_Project/main/AMIT_Bank_Churn_FINAL.ipynb)
- [Dashboard code](Bank_Churn_Project/main/dashboard.py)

![SHAP summary](Bank_Churn_Project/main/shap_summary.png)

The deployable version, with an API, Docker and model retraining, is in
[Customer-Churn-Prediction-Automated-Retraining-System](https://github.com/MrMazen101/Customer-Churn-Prediction-Automated-Retraining-System).
