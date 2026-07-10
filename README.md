# 🧠 Deep Learning Sentiment Classification & Model Zoo

A comprehensive machine learning research framework designed to classify website reviews into five distinct sentiment categories (Bad, Very Bad, Good, Very Good, Excellent). 

This repository documents the evolution of a sentiment classifier from a baseline CNN to a highly stable probability-averaging ensemble, culminating in the exploration of State-of-the-Art Transformer architectures (DistilBERT).

## 🚀 The Core Challenge: Extreme Class Imbalance
The primary dataset consisted of ~2,500 samples with severe class imbalances. Standard baseline neural networks (Trial 1) immediately memorized the dataset, achieving 95% Training Accuracy but failing to generalize (45% Validation Accuracy). 

To solve this, a rigorous **Data Engineering** and **Architectural Optimization** pipeline was implemented.

## 🏗️ Pipeline & Experimental Stages

### 📁 `1-Data-Engineering/`
* **Dual-Stage Augmentation:** Solved class imbalance by combining NLTK-based synonym replacement with synthetic Back-Translation (English → French → English).
* **Semantic Cleaning:** Implemented custom dictionary mappings to translate high-value emojis (e.g., "😡", "😍") into heavily weighted text tokens ("angry", "loved") prior to vectorization.

### 📁 `2-CNN-Experiments/`
* Documented 20 systematic trials to optimize Convolutional Neural Networks.
* **The Final Synthesis (Trial 20):** Achieved maximum stability with zero overfitting by combining Parallel Conv1D branches (Kernels 3,4,5), Global Average Pooling, and frozen pre-trained **GloVe Embeddings**.

### 📁 `3-RNN-Architectures/`
* Evaluated sequential memory networks including **BiLSTM**, **GRU**, and **BiGRU**.
* Conducted comparative analysis on the impact of linguistic stemming vs. lemmatization on recurrent network performance.

### 📁 `4-Transformers/`
* Integrated Hugging Face's `TFDistilBertForSequenceClassification` to benchmark self-attention mechanisms against classic sequential and convolutional feature extractors.

### 📁 `5-Ensemble-Inference/`
* **Soft-Voting Ensemble:** A unified inference engine that averages the prediction probabilities of the optimized CNN and BiLSTM networks, significantly boosting overall generalization on unseen test data.

## 🛠️ Tech Stack
* **Deep Learning:** TensorFlow 2.x, Keras, Hugging Face Transformers
* **NLP Processing:** NLTK, Deep-Translator, Pre-trained GloVe (100d/200d)
* **Data Science:** Pandas, NumPy, Scikit-Learn