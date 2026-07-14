# ML/NLP Foundations Archive

A consolidated archive of early machine learning, deep learning, and NLP
coursework/practice projects (2018–2020) — CNNs, classical ML, and NLP
fundamentals built while learning the field.

For current production and GenAI/agentic work, see:
- [qraftai](https://github.com/risx3/qraftai) — async RAG SDK
- [ai-dev-team](https://github.com/risx3/ai-dev-team) — multi-agent coding system
- [Multi-Agent-Data-Scientist](https://github.com/risx3/Multi-Agent-Data-Scientist)

## Index

| Area | Projects | Techniques |
|---|---|---|
| Computer Vision | 6 projects | image classification, medical imaging |
| NLP | 9 projects | TF-IDF, sentiment, summarization, spam detection, embeddings |
| Classical ML | 7 projects | regression, decision trees, random forests |
| Deep Learning Basics | 2 projects | from-scratch NN, text classification |
| Reference | 1 project | catalog of classical ML algorithm notebooks |

## Projects

### Computer Vision (`computer-vision/`)
- [`hindi-handwriting-cnn`](computer-vision/hindi-handwriting-cnn) — CNN that recognizes handwritten Devanagari (Hindi) characters in real time via webcam.
- [`digit-recognizer-cnn`](computer-vision/digit-recognizer-cnn) — MNIST digit recognizer covering computer vision fundamentals.
- [`emoji-classifier-cnn`](computer-vision/emoji-classifier-cnn) — CNN-based hand gesture recognizer that overlays emoji stickers on webcam feed.
- [`chest-xray-pneumonia-cnn`](computer-vision/chest-xray-pneumonia-cnn) — CNN for detecting pneumonia from chest X-ray images.
- [`dogs-vs-cats-cnn`](computer-vision/dogs-vs-cats-cnn) — Binary image classifier distinguishing dogs from cats.
- [`malaria-cell-detection-cnn`](computer-vision/malaria-cell-detection-cnn) — CNN for detecting malaria infection in cell images.

### NLP (`nlp/`)
- [`text-summarization`](nlp/text-summarization) — Extractive text summarization built from scratch with TF-IDF sentence scoring.
- [`text-summarization-v2`](nlp/text-summarization-v2) — Extractive summarization using the `sumy` library's TextRank and LSA summarizers.
- [`sentiment-analysis`](nlp/sentiment-analysis) — Classifies the emotional tone (positive/negative/neutral) of text, applied to airline tweets.
- [`spam-detection`](nlp/spam-detection) — Classifies email/SMS messages as spam or ham.
- [`tfidf-recommender`](nlp/tfidf-recommender) — TF-IDF-based content recommender system (movie dataset).
- [`article-spinner`](nlp/article-spinner) — Automated article rewriting via synonym replacement and Markov-style spinning.
- [`tfidf-basics`](nlp/tfidf-basics) — Fundamentals of TF-IDF term weighting.
- [`cbow-embeddings`](nlp/cbow-embeddings) — Continuous Bag of Words model for training word embeddings.
- [`text-classification`](nlp/text-classification) — ANN-based text classification pipeline.

### Classical ML (`classical-ml/`)
- [`house-prices-regression`](classical-ml/house-prices-regression) — Kaggle House Prices: feature engineering, random forests, and gradient boosting (XGBoost).
- [`pima-diabetes-prediction`](classical-ml/pima-diabetes-prediction) — Predicts onset of diabetes from diagnostic measures.
- [`titanic-logistic-regression`](classical-ml/titanic-logistic-regression) — Kaggle Titanic: predicting survival with logistic regression.
- [`suv-logistic-regression`](classical-ml/suv-logistic-regression) — Logistic regression on SUV purchase data.
- [`linear-regression`](classical-ml/linear-regression) — Linear regression fundamentals (head size vs. brain weight dataset).
- [`decision-tree`](classical-ml/decision-tree) — Decision tree classifier fundamentals.
- [`random-forest`](classical-ml/random-forest) — Random forest ensemble learning fundamentals.

### Deep Learning Basics (`deep-learning-basics/`)
- [`neural-network-from-scratch`](deep-learning-basics/neural-network-from-scratch) — Single hidden-layer neural network implemented from scratch in NumPy, compared against scikit-learn's logistic regression.
- [`fake-real-news-classifier`](deep-learning-basics/fake-real-news-classifier) — TensorFlow/Keras neural network classifying news articles as fake or real.

### Reference (root level)
- [`ml-algorithms-reference`](ml-algorithms-reference) — Catalog of classical ML algorithm notebooks (decision tree, linear/logistic/polynomial regression, LDA, PCA, naive Bayes, random forest, SVM).
