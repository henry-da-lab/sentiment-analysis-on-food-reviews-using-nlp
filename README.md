# Sentiment Analysis on Amazon Food Reviews using NLP

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![NLP](https://img.shields.io/badge/NLP-Text%20Analytics-orange)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-green)
![Transformers](https://img.shields.io/badge/Transformers-HuggingFace-yellow)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A large-scale NLP project that performs **binary sentiment classification** on **568,000+ Amazon Fine Food Reviews**, comparing traditional machine learning models with a transformer-based approach.

**Note:** A full technical report with methodology, EDA, and analysis is included in this repository.

---

## Project Overview

- **Task:** Binary sentiment classification (Positive vs Negative)
- **Dataset:** Amazon Fine Food Reviews (Kaggle)
- **Scale:** 568k+ reviews
- **Models Compared:**
  - Logistic Regression (TF-IDF)
  - Multinomial Naive Bayes
  - DistilBERT Transformer
- **Best Model:** Logistic Regression (89% accuracy, 0.94 AUC)

This project demonstrates how **well-tuned classical ML models can outperform deep learning models** on large, sparse text datasets.

---

## Why This Project Matters

- Evaluates **model trade-offs**: accuracy vs interpretability vs compute cost
- Highlights **real-world NLP challenges** such as class imbalance
- Shows that **complex models aren’t always better**
- Designed with **production and scalability considerations**

---

## Dataset Summary

- Source: Kaggle (Amazon Fine Food Reviews)
- Reviews labeled as:
  - **Positive (1):** Rating > 3
  - **Negative (0):** Rating ≤ 3
- Dataset is **heavily skewed toward positive reviews**

---

## Pipeline

1. Data cleaning & deduplication  
2. Text preprocessing (NLTK)  
3. Feature extraction using **TF-IDF**  
4. Model training & evaluation  
5. Performance comparison  

(Full details available in the report.)

---

## Model Performance

| Model | Accuracy | Neg F1 | Pos F1 | AUC | Training Time |
|-----|---------|--------|--------|-----|---------------|
| **Logistic Regression** | **0.89** | 0.75 | 0.94 | **0.94** | 16.9s |
| Multinomial Naive Bayes | 0.82 | 0.34 | 0.90 | 0.91 | **0.34s** |
| DistilBERT Transformer | 0.83 | 0.69 | 0.89 | 0.83 | ~1 hour |

**Key takeaway:**  
Logistic Regression achieved the best overall performance while being significantly faster and more interpretable than the transformer model.
