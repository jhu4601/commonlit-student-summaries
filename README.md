# CommonLit — Evaluating Student Summaries
**Kaggle CommonLit: Evaluate Student Summaries Competition** | NLP Regression

## Overview
Predicted the quality of student-written summaries of reading passages across
two dimensions: content and wording. Combined transformer-based text embeddings
with gradient boosting regression for a hybrid NLP + ML pipeline.

## Approach
- **Text tokenization** using RoBERTa tokenizer (Hugging Face Transformers)
- **Sentence embeddings** generated from pretrained RoBERTa model (PyTorch)
- **Multi-output regression** to simultaneously predict content and wording scores
- **Model:** XGBoost Regressor wrapped in MultiOutputRegressor
- **Evaluation metric:** MCRMSE (Mean Columnwise Root Mean Squared Error)

## Pipeline
Raw student summaries -> RoBERTa tokenization -> contextual embeddings -> XGBoost multi-output regression -> content score + wording score

## Tools Used
Python (Hugging Face Transformers, PyTorch, XGBoost, scikit-learn,
pandas, numpy)

## Competition
[Kaggle CommonLit: Evaluate Student Summaries](https://www.kaggle.com/competitions/commonlit-evaluate-student-summaries)
