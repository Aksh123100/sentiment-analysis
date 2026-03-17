import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping

df = pd.read_csv('./IMDB Dataset.csv')
print(df.shape)
print(df.head())


df['label'] = df['sentiment'].map({'positive':1, 'negative':0})

X_train_text, X_test_text, y_train, y_test = train_test_split(
    df['review'].values, 
    df['label'].values, 
    test_size=0.2, random_state=42
)

vocab_size = 10000
max_length = 120

tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train_text)

X_train_seq = tokenizer.texts_to_sequences(X_train_text)
X_test_seq = tokenizer.texts_to_sequences(X_test_text)


X_train_pad = pad_sequences(X_train_seq, maxlen=max_length, padding='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=max_length, padding='post')

print(f"trining shape: {X_train_pad.shape}")
print(f"testing shape: {X_test_pad.shape}")

model = Sequential([
    Embedding(vocab_size, 128, input_length=max_length),
    Bidirectional(LSTM(64, dropout=0.2, recurrent_dropout=0.2)),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

history = model.fit(X_train_pad, y_train, 
   epochs=3, 
   batch_size=128, 
   validation_split=0.2,
   callbacks=[early_stop],
   verbose=1
   )

test_loss, test_acc = model.evaluate(X_test_pad, y_test)
print(f"Test Accuracy: {test_acc*100:.2f}%")

import pickle

save_path = 'C:/Users/akshs/Desktop/'

model.save(save_path + 'imdb_sentiment_model.h5')
print(f"✓ Model saved to {save_path}imdb_sentiment_model.h5")

with open(save_path + 'tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
print(f"✓ Tokenizer saved to {save_path}tokenizer.pickle")

print("\n✅ Files saved to Desktop!")
