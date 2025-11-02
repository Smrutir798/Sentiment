import os
import re
import pickle
import string

import numpy as np
import pandas as pd
import streamlit as st

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from nltk.stem import WordNetLemmatizer

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Activation, Dropout
from tensorflow.keras.models import Model
import tensorflow as tf
from tensorflow.keras.optimizers import RMSprop

st.set_page_config(page_title="Sentiment Analysis", layout="centered")

DATA_PATH = "training.1600000.processed.noemoticon.csv"
MODEL_PATH = "sentiment_analysis_model.h5"
TOKENIZER_PATH = "tokenizer.pickle"
MAX_LEN = 500
NUM_WORDS = 2000


@st.cache(suppress_st_warning=True, allow_output_mutation=True)
def ensure_nltk():
    try:
        stopwords.words("english")
    except Exception:
        nltk.download("stopwords")
    try:
        nltk.data.find("tokenizers/punkt")
    except Exception:
        nltk.download("punkt")
    try:
        nltk.data.find("corpora/wordnet")
    except Exception:
        nltk.download("wordnet")
    try:
        nltk.data.find("corpora/omw-1.4")
    except Exception:
        nltk.download("omw-1.4")


def preprocess_text(text, stopwords_set, tokenizer, lemmatizer):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    # remove emails
    text = re.sub(r"@[^\s]+", " ", text)
    # remove urls
    text = re.sub(r"((www\.[^\s]+)|(https?://[^\s]+))", " ", text)
    # remove numbers
    text = re.sub(r"[0-9]+", " ", text)
    # reduce repeated characters (so cooool -> col)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    # tokenize words
    tokens = tokenizer.tokenize(text)
    # remove stopwords and punctuation
    tokens = [t for t in tokens if t not in stopwords_set]
    # lemmatize
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return tokens


def build_model(max_len=MAX_LEN, num_words=NUM_WORDS):
    inputs = Input(name="inputs", shape=[max_len])
    layer = Embedding(num_words, 50, input_length=max_len)(inputs)
    layer = LSTM(64)(layer)
    layer = Dense(256, name="FC1")(layer)
    layer = Activation("relu")(layer)
    layer = Dropout(0.5)(layer)
    layer = Dense(1, name="out_layer")(layer)
    layer = Activation("sigmoid")(layer)
    model = Model(inputs=inputs, outputs=layer)
    model.compile(loss="binary_crossentropy", optimizer=RMSprop(), metrics=["accuracy"])
    return model


def load_or_prepare_data(sample_per_class=20000):
    if not os.path.exists(DATA_PATH):
        st.error(f"Data file not found: {DATA_PATH}. Please place the CSV in the app folder.")
        return None, None

    data = pd.read_csv(DATA_PATH, encoding="ISO-8859-1", engine="python", header=None)
    data.columns = ["label", "time", "date", "query", "username", "text"]
    data = data[["text", "label"]]
    # convert label 4 to 1
    data.loc[data.label == 4, "label"] = 1
    data_pos = data[data.label == 1].iloc[:sample_per_class]
    data_neg = data[data.label == 0].iloc[:sample_per_class]
    data_small = pd.concat([data_pos, data_neg]).reset_index(drop=True)
    return data_small.text.tolist(), data_small.label.values


def train_and_save(sample_per_class=20000, epochs=6, batch_size=80):
    ensure_nltk()
    st.info("Loading and preprocessing data (this may take a few minutes)...")
    texts, labels = load_or_prepare_data(sample_per_class=sample_per_class)
    if texts is None:
        return None

    stopwords_set = set(stopwords.words("english"))
    regex_tok = RegexpTokenizer(r"\w+")
    lemmatizer = WordNetLemmatizer()

    processed = [preprocess_text(t, stopwords_set, regex_tok, lemmatizer) for t in texts]

    tok = Tokenizer(num_words=NUM_WORDS)
    tok.fit_on_texts(processed)

    sequences = tok.texts_to_sequences(processed)
    X = sequence.pad_sequences(sequences, maxlen=MAX_LEN)
    y = np.array(labels)

    # train/test split
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)

    model = build_model()

    with st.spinner("Training model — this can take several minutes depending on your machine..."):
        history = model.fit(X_train, y_train, batch_size=batch_size, epochs=epochs, validation_split=0.1, verbose=1)

    accr = model.evaluate(X_test, y_test, verbose=0)
    st.success(f"Training finished. Test accuracy: {accr[1]:.4f}")

    # save model and tokenizer
    model.save(MODEL_PATH)
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tok, f)
    st.info(f"Saved model to {MODEL_PATH} and tokenizer to {TOKENIZER_PATH}")
    return model


def build_tokenizer_from_data(sample_per_class=20000):
    """Create a tokenizer by loading and preprocessing the CSV data. Saves tokenizer to TOKENIZER_PATH."""
    ensure_nltk()
    texts, labels = load_or_prepare_data(sample_per_class=sample_per_class)
    if texts is None:
        return None

    stopwords_set = set(stopwords.words("english"))
    regex_tok = RegexpTokenizer(r"\w+")
    lemmatizer = WordNetLemmatizer()

    processed = [preprocess_text(t, stopwords_set, regex_tok, lemmatizer) for t in texts]

    tok = Tokenizer(num_words=NUM_WORDS)
    tok.fit_on_texts(processed)

    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tok, f)

    return tok


def safe_load_model(path):
    """Load a Keras model, retrying with an LSTM compatibility wrapper if needed.

    This handles cases where the saved model config contains kwargs (e.g. 'time_major')
    that the local LSTM implementation doesn't accept.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    try:
        return tf.keras.models.load_model(path, compile=False)
    except Exception as e:
        msg = str(e)
        if "Unrecognized keyword arguments" in msg or "time_major" in msg:
            try:
                from tensorflow.keras.layers import LSTM as KerasLSTM

                class LSTMCompat(KerasLSTM):
                    def __init__(self, *args, **kwargs):
                        # remove problematic kwargs that might be present in saved configs
                        kwargs.pop("time_major", None)
                        kwargs.pop("go_backwards", None)
                        super().__init__(*args, **kwargs)

                    @classmethod
                    def from_config(cls, config):
                        # Called during deserialization — strip unsupported keys
                        config = dict(config)
                        config.pop("time_major", None)
                        config.pop("go_backwards", None)
                        return super(LSTMCompat, cls).from_config(config)

                return tf.keras.models.load_model(path, custom_objects={"LSTM": LSTMCompat}, compile=False)
            except Exception:
                # re-raise original for clarity
                raise e
        else:
            raise


def predict_text(model, tokenizer, raw_text):
    ensure_nltk()
    stopwords_set = set(stopwords.words("english"))
    regex_tok = RegexpTokenizer(r"\w+")
    lemmatizer = WordNetLemmatizer()
    tokens = preprocess_text(raw_text, stopwords_set, regex_tok, lemmatizer)
    seq = tokenizer.texts_to_sequences([tokens])
    pad = sequence.pad_sequences(seq, maxlen=MAX_LEN)
    pred = model.predict(pad)
    return float(pred[0][0])


def main():
    st.title("Sentiment Analysis — Streamlit")

    st.markdown(
        "This app uses the Sentiment140 dataset and the same preprocessing / LSTM model from the notebook. You can train a model (CPU training may be slow) or load an existing `sentiment_analysis_model.h5` if present."
    )

    ensure_nltk()

    # Try to auto-load a pre-trained model + tokenizer (user has trained model available)
    if os.path.exists(MODEL_PATH):
        try:
            model = safe_load_model(MODEL_PATH)
            st.session_state["model"] = model

            # tokenizer present?
            if os.path.exists(TOKENIZER_PATH):
                try:
                    with open(TOKENIZER_PATH, "rb") as f:
                        tok = pickle.load(f)
                    st.session_state["tokenizer"] = tok
                    st.success("Loaded saved model and tokenizer from disk.")
                except Exception as e:
                    st.error(f"Failed to load tokenizer: {e}")
                    st.info("You can recreate tokenizer from the CSV below.")
            else:
                # attempt to recreate tokenizer from CSV data
                if os.path.exists(DATA_PATH):
                    with st.spinner("Tokenizer not found — recreating from CSV (this may take a few minutes)..."):
                        tok = build_tokenizer_from_data(sample_per_class=20000)
                    if tok is not None:
                        st.session_state["tokenizer"] = tok
                        st.success("Tokenizer recreated from CSV and saved to disk.")
                    else:
                        st.warning("Failed to recreate tokenizer from CSV. You can train a tokenizer by running training in-app or placing a tokenizer.pkl file in the folder.")
                else:
                    st.warning("Tokenizer not found and CSV data is missing — cannot recreate tokenizer.")
        except Exception as e:
            st.error(f"Failed to load saved model: {e}")
            st.info("If you want to train a model in-app, the training button is available below.")
    else:
        st.warning("Saved model not found. Place 'sentiment_analysis_model.h5' (and optional 'tokenizer.pkl') in the app folder.")
        st.info("If you want to train a model in-app, click the button below (CPU training can be slow).")

    # Offer an optional train button (kept for convenience) but primary flow assumes pre-trained model exists
    if st.button("Train model now (optional)"):
        model = train_and_save()
        st.session_state["model"] = model

    st.markdown("---")

    # If a model was loaded in this session, ensure tokenizer is available
    model = st.session_state.get("model") if "model" in st.session_state else None
    tokenizer = st.session_state.get("tokenizer") if "tokenizer" in st.session_state else None

    if model is None and os.path.exists(MODEL_PATH) and os.path.exists(TOKENIZER_PATH):
        # lazy load
        if st.button("Auto-load existing model from disk"):
            model = safe_load_model(MODEL_PATH)
            with open(TOKENIZER_PATH, "rb") as f:
                tokenizer = pickle.load(f)
            st.session_state["model"] = model
            st.session_state["tokenizer"] = tokenizer
            st.success("Model loaded.")

    st.header("Try it — enter text to classify")
    user_text = st.text_area("Enter text", "I love this product! It works great and exceeded my expectations.")
    if st.button("Predict"):
        if model is None or tokenizer is None:
            # attempt to load
            if os.path.exists(MODEL_PATH) and os.path.exists(TOKENIZER_PATH):
                model = safe_load_model(MODEL_PATH)
                with open(TOKENIZER_PATH, "rb") as f:
                    tokenizer = pickle.load(f)
            else:
                st.error("No trained model available. Either train a model or load `sentiment_analysis_model.h5` and `tokenizer.pkl` into the app folder.")
                st.stop()

        score = predict_text(model, tokenizer, user_text)
        st.write(f"Predicted probability (positive): {score:.4f}")
        if score > 0.5:
            st.success("Positive sentiment")
        else:
            st.error("Negative sentiment")

    st.markdown("---")
    st.markdown("## Notes")
    st.markdown(
        "- Training on CPU can take many minutes. Select smaller sample sizes by editing `sample_per_class` inside `train_and_save` if you need quicker turnaround.\n- The app saves `sentiment_analysis_model.h5` and `tokenizer.pkl` in the app folder after training."
    )


if __name__ == "__main__":
    main()
