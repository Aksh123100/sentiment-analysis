"""
IMDB Sentiment Analysis - Streamlit Web App
FOR CSV DATASET VERSION (with saved tokenizer)

USAGE:


"""

import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Page configuration
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .positive {
        background-color: #d4edda;
        border: 2px solid #28a745;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .negative {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("🎬 Movie Review Sentiment Analyzer")
st.markdown("""
This AI model analyzes movie reviews and predicts whether they're **positive** or **negative**.  
Built with Bidirectional LSTM and trained on 50,000 IMDB reviews.
""")

# Sidebar
st.sidebar.title("About")
st.sidebar.info("""
**Model Details:**
- Architecture: Bidirectional LSTM
- Training Data: 50,000 IMDB reviews
- Accuracy: 85%
- Framework: TensorFlow/Keras

**Created by:** Aksh Singhal  
**GitHub:** [github.com/Aksh123100](https://github.com/Aksh123100)
""")

st.sidebar.title("How it works")
st.sidebar.markdown("""
1. Enter a movie review
2. Model processes the text
3. AI predicts sentiment
4. Get result with confidence score!
""")

# Configuration (MATCH YOUR TRAINING SETTINGS)
MAX_LENGTH = 120  # From your data.py
VOCAB_SIZE = 10000  # Standard for IMDB

# Load model and tokenizer
@st.cache_resource
def load_resources():
    """Load model and tokenizer"""
    try:
        # Load trained model
        model = load_model('imdb_sentiment_model.h5')
        
        # Load tokenizer
        with open('tokenizer.pickle', 'rb') as handle:
            tokenizer = pickle.load(handle)
        
        return model, tokenizer
    except FileNotFoundError as e:
        st.error(f"Error: {e}")
        st.info("Make sure both 'imdb_sentiment_model.h5' and 'tokenizer.pickle' are in the same folder!")
        return None, None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

# Preprocessing function
def preprocess_text(text, tokenizer):
    """Convert text to padded sequence"""
    # Convert to sequence
    sequence = tokenizer.texts_to_sequences([text])
    
    # Pad sequence
    padded = pad_sequences(sequence, maxlen=MAX_LENGTH, padding='post', truncating='post')
    
    return padded

# Prediction function
def predict_sentiment(text, model, tokenizer):
    """Predict sentiment of input text"""
    # Preprocess
    processed = preprocess_text(text, tokenizer)
    
    # Predict
    prediction = model.predict(processed, verbose=0)[0][0]
    
    # Determine sentiment
    if prediction > 0.5:
        sentiment = "POSITIVE"
        confidence = prediction * 100
        emoji = "😊"
    else:
        sentiment = "NEGATIVE"
        confidence = (1 - prediction) * 100
        emoji = "😞"
    
    return sentiment, confidence, emoji

# Load resources
model, tokenizer = load_resources()

# Main interface
if model is not None and tokenizer is not None:
    
    # Example reviews
    st.subheader("Try these examples or write your own:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("😊 Positive Example"):
            st.session_state['review_text'] = "This movie was absolutely fantastic! The acting was superb and the story kept me engaged throughout. Definitely recommend!"
    
    with col2:
        if st.button("😞 Negative Example"):
            st.session_state['review_text'] = "Terrible movie. Boring plot, bad acting, and a complete waste of time. I want my money back!"
    
    with col3:
        if st.button("😐 Mixed Example"):
            st.session_state['review_text'] = "The movie had some good moments but overall it was just okay. Nothing special."
    
    # Text input
    review_text = st.text_area(
        "Enter a movie review:",
        value=st.session_state.get('review_text', ''),
        height=150,
        placeholder="Type your movie review here... (e.g., 'This movie was amazing!')",
        key='input'
    )
    
    # Predict button
    if st.button("🔮 Analyze Sentiment", type="primary"):
        if review_text.strip():
            with st.spinner("Analyzing review..."):
                sentiment, confidence, emoji = predict_sentiment(review_text, model, tokenizer)
                
                st.markdown("---")
                
                # Display result
                if sentiment == "POSITIVE":
                    st.markdown(f"""
                        <div class="positive">
                            <h1>{emoji} {sentiment}</h1>
                            <h3>Confidence: {confidence:.1f}%</h3>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div class="negative">
                            <h1>{emoji} {sentiment}</h1>
                            <h3>Confidence: {confidence:.1f}%</h3>
                        </div>
                    """, unsafe_allow_html=True)
                
                # Additional info
                st.markdown("---")
                st.subheader("Review Statistics:")
                col1, col2, col3 = st.columns(3)
                
                word_count = len(review_text.split())
                char_count = len(review_text)
                
                with col1:
                    st.metric("Words", word_count)
                with col2:
                    st.metric("Characters", char_count)
                with col3:
                    st.metric("Sentiment Score", f"{confidence:.1f}%")
        
        else:
            st.warning("Please enter a review first!")
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #666;'>
            <p>Built with ❤️ using TensorFlow, Keras, and Streamlit</p>
            <p>Model trained on IMDB dataset (50,000 reviews)</p>
        </div>
    """, unsafe_allow_html=True)

else:
    st.error("Failed to load model or tokenizer.")
    st.info("""
    **Required files:**
    - `imdb_sentiment_model.h5` (your trained model)
    - `tokenizer.pickle` (your trained tokenizer)
    
    Make sure both files are in the same directory as this app!
    """)
