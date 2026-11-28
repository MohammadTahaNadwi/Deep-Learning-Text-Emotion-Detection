# Deep Learning: Text-Based Emotion Detection

## Project Overview

This project was completed as part of the Deep Learning module for my MSc in Data Science and Business Analytics at Asia Pacific University (APU), Malaysia.

The project explores the use of deep learning techniques to identify emotions expressed in short English text.

Two deep learning architectures were implemented and compared:

1. Bidirectional Long Short-Term Memory (BiLSTM) with pre-trained GloVe embeddings.
2. Fine-tuned DistilBERT transformer model.

Both models were trained and evaluated using the Emotion (CARER) dataset. The study compares their classification performance, training time and inference efficiency.

## Project Objectives

- Explore deep learning approaches for text-based emotion detection.
- Review existing research on emotion classification.
- Prepare and preprocess the Emotion (CARER) dataset.
- Implement a BiLSTM model using GloVe embeddings.
- Fine-tune DistilBERT for emotion classification.
- Perform hyperparameter tuning and validation.
- Evaluate and compare both models.
- Analyse the trade-off between predictive performance and computational cost.

## Technologies and Tools

- Python
- Google Colab
- TensorFlow and Keras
- Hugging Face Transformers
- Hugging Face Datasets
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- GloVe Twitter Word Embeddings
- DistilBERT

## Dataset

The project uses the Emotion (CARER) dataset introduced by Saravia et al. (2018).

It contains short English text samples labelled with six emotion categories.

| Emotion Label | Category |
|---|---|
| 0 | Sadness |
| 1 | Joy |
| 2 | Love |
| 3 | Anger |
| 4 | Fear |
| 5 | Surprise |

### Dataset Distribution

| Dataset Split | Records |
|---|---:|
| Training | 16,000 |
| Validation | 2,000 |
| Testing | 2,000 |
| **Total** | **20,000** |

**Dataset:** [Emotion (CARER) – Hugging Face](https://huggingface.co/datasets/dair-ai/emotion)

**GloVe embeddings:** [GloVe Twitter Pre-trained Word Embeddings](https://nlp.stanford.edu/projects/glove/)

## Methodology

The project followed these main stages:

1. Dataset loading and exploration.
2. Text preprocessing and tokenisation.
3. BiLSTM model development.
4. DistilBERT model fine-tuning.
5. Hyperparameter tuning and validation.
6. Final model evaluation and comparison.

### 1. Data Preprocessing

Separate preprocessing pipelines were developed for the two architectures.

**BiLSTM preprocessing:**
- Keras Tokenizer.
- Vocabulary limited to 20,000 words.
- Conversion of text into integer sequences.
- Padding and truncation.
- Maximum sequence length of 40 tokens.
- Out-of-vocabulary token handling.
- Pre-trained 100-dimensional GloVe Twitter embeddings.

**DistilBERT preprocessing:**
- Pre-trained DistilBERT WordPiece tokenizer.
- Input IDs generation.
- Attention masks.
- Padding and truncation.
- Maximum sequence length of 40 tokens.

The BiLSTM tokenizer was fitted using the training data only to avoid data leakage.

### 2. Model 1: BiLSTM with GloVe Embeddings

The first model used a Bidirectional LSTM architecture with pre-trained GloVe Twitter embeddings.

The architecture included:

- 100-dimensional GloVe embedding layer.
- Bidirectional LSTM with 128 units per direction.
- Dropout regularisation.
- Dense layer with ReLU activation.
- Six-unit softmax output layer.

The final selected configuration was B6.

| Hyperparameter | Value |
|---|---|
| LSTM units | 128 |
| Embedding dimensions | 100 |
| Embeddings trainable | No |
| Dropout | 0.6 |
| L2 regularisation | 0.0005 |
| Learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 15 |
| Sequence length | 40 |
| Early stopping | Yes |

### 3. Model 2: Fine-Tuned DistilBERT

The second model used the pre-trained `distilbert-base-uncased` transformer.

A classification layer was used to predict the six emotion categories. The model was fine-tuned using the training dataset.

The final selected configuration was D2.

| Hyperparameter | Value |
|---|---|
| Architecture | DistilBERT |
| Transformer layers | 6 |
| Learning rate | 5e-5 |
| Batch size | 32 |
| Maximum epochs | 3 |
| Sequence length | 40 |
| Weight decay | 0.01 |

## Hyperparameter Tuning and Validation

Several experiments were conducted independently for each model.

For BiLSTM, the experiments included:
- LSTM unit numbers.
- Dropout rate.
- Embedding trainability.
- Learning rate.
- L2 regularisation.

For DistilBERT, the experiments included:
- Learning rate.
- Number of training epochs.
- Batch size.

Validation macro-F1 was used as the main selection metric because the dataset contains an imbalance between emotion categories.

The test dataset was kept separate from the tuning process and used for the final evaluation.

## Results and Model Comparison

The final models were evaluated on the unseen test dataset containing 2,000 samples.

### Overall Performance

| Evaluation Metric | BiLSTM (B6) | DistilBERT (D2) |
|---|---:|---:|
| Accuracy | 89.00% | 92.45% |
| Macro Precision | 0.8296 | 0.8969 |
| Macro Recall | 0.8591 | 0.8737 |
| Macro F1-score | 0.8420 | 0.8832 |
| Training Time | 40.13 seconds | 290.60 seconds |
| Inference Time per Example | 0.000174 seconds | 0.001184 seconds |

### Per-Class F1-score

| Emotion | BiLSTM | DistilBERT |
|---|---:|---:|
| Sadness | 0.9269 | 0.9558 |
| Joy | 0.9170 | 0.9471 |
| Love | 0.7899 | 0.8274 |
| Anger | 0.8861 | 0.9144 |
| Fear | 0.8702 | 0.8983 |
| Surprise | 0.6620 | 0.7563 |

### Key Findings

- DistilBERT achieved the highest test accuracy of 92.45%.
- BiLSTM achieved a test accuracy of 89.00%.
- DistilBERT achieved a higher macro-F1 score of 0.8832 compared with 0.8420 for BiLSTM.
- DistilBERT achieved higher F1-scores across all six emotion categories.
- Surprise was the most difficult category for both models.
- BiLSTM required significantly less training and inference time.

DistilBERT took approximately 7.2 times longer to train and 6.8 times longer to perform inference per example.

## Visualisation and Evaluation

The project includes visual analysis to understand and compare model performance.

The evaluation includes:

- Training and validation curves.
- Overfitting analysis.
- Confusion matrices.
- Per-class F1-score analysis.
- Model performance comparisons.

These visualisations helped identify model weaknesses and understand how each architecture performed across the six emotion categories.

## Limitations

The project identified several limitations:

- The CARER dataset uses distant supervision, so some emotion labels may be noisy.
- The dataset contains an imbalance between emotion categories.
- Surprise remained the most challenging emotion to classify.
- Only two deep learning architectures were compared.
- The maximum sequence length was limited to 40 tokens.
- Experiments were conducted using the available Google Colab T4 GPU environment.

## Conclusion

This project demonstrates the application of deep learning to text-based emotion detection.

The experimental results showed that fine-tuned DistilBERT achieved better classification performance than BiLSTM with GloVe embeddings.

However, BiLSTM required considerably less computational time, making it a useful alternative when processing efficiency is important.

The study highlights the importance of considering both model performance and computational requirements when selecting deep learning architectures for Natural Language Processing applications.

## Repository Structure

```text
Deep-Learning-Text-Emotion-Detection/
│
├── README.md
├── Mohammad_Taha_Nadwi_Deep_Learning.ipynb
├── dataset_links.txt
│
└── Documentation/
    ├── Deep_Learning_Assignment_Report.pdf
    └── Deep_Learning_Assignment_Brief.docx
```

## Learning Outcomes

Through this project, I gained practical experience in:

- Natural Language Processing.
- Text preprocessing and tokenisation.
- Deep learning model development.
- Recurrent neural networks and BiLSTM.
- Pre-trained word embeddings using GloVe.
- Transformer models and DistilBERT fine-tuning.
- Hyperparameter tuning and validation.
- Classification metrics and model evaluation.
- Overfitting analysis.
- Comparing model performance and computational efficiency.

## Author

**Mohammad Taha Nadwi**

MSc Data Science and Business Analytics  
Asia Pacific University, Malaysia

GitHub: [MohammadTahaNadwi](https://github.com/MohammadTahaNadwi)
