# 🎬 IMDB Sentiment Analysis API & Web App

This project provides a complete machine learning solution for analyzing the sentiment of movie reviews. It leverages a Bidirectional LSTM (Long Short-Term Memory) neural network trained on the IMDB dataset (50,000 reviews) to predict whether a given review is **positive** or **negative** with **85% accuracy**.

The project includes two main components:
1.  **FastAPI Backend (`fastapi_csv.py`)**: A high-performance RESTful API for integrating sentiment analysis into other applications.
2.  **Streamlit Web App (`app_csv.py`)**: An interactive, user-friendly frontend for real-time sentiment prediction.

## ✨ Features

*   **Accurate Predictions**: Powered by a robust Bidirectional LSTM deep learning model.
*   **Real-time Analysis**: Get instant sentiment predictions and confidence scores.
*   **FastAPI Backend**:
    *   Single review prediction endpoint (`/predict`).
    *   Batch processing endpoint for multiple reviews (`/predict/batch`).
    *   Built-in Swagger UI documentation (`/docs`).
    *   Health check and model statistics endpoints.
*   **Streamlit Frontend**:
    *   Clean, interactive UI.
    *   Built-in examples (Positive, Negative, Mixed).
    *   Detailed review statistics (word count, character count, confidence score).
*   **Lightweight Deployment**: The large training dataset (CSV) is excluded from the repository. Only the compiled model (`.h5`) and tokenizer (`.pickle`) are needed to run the apps.

## 🚀 Quick Start

### Prerequisites

*   Python 3.8+
*   TensorFlow
*   FastAPI
*   Uvicorn
*   Streamlit
*   NumPy

Install the required packages using pip:

```bash
pip install tensorflow fastapi uvicorn streamlit numpy pydantic
```

### Required Files

Ensure you have the following files in the root directory before running either application:
1.  `imdb_sentiment_model.h5`: The trained Keras model.
2.  `tokenizer.pickle`: The saved text tokenizer.

*(Note: The `IMDB Dataset.csv` is not required to run the API or the Web App.)*

### Running the FastAPI Backend

1.  Open your terminal in the project directory.
2.  Start the FastAPI server:
    ```bash
    uvicorn fastapi_csv:app --reload
    ```
3.  The API will be available at: `http://localhost:8000`
4.  View the interactive API documentation (Swagger UI) at: `http://localhost:8000/docs`

### Running the Streamlit Web App

1.  Open your terminal in the project directory.
2.  Start the Streamlit app:
    ```bash
    streamlit run app_csv.py
    ```
3.  The web app will automatically open in your default browser, usually at `http://localhost:8501`.

## 🛠 Model Information

*   **Architecture**: Bidirectional LSTM
*   **Training Data**: 50,000 IMDB movie reviews
*   **Vocabulary Size**: 10,000 words
*   **Max Sequence Length**: 250 (API) / 120 (Web App)
*   **Accuracy**: ~85%

## 👤 Author

**Aksh Singhal**
*   GitHub: [Aksh123100](https://github.com/Aksh123100)
