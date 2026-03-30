import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Set Streamlit page configuration
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

# Download NLTK resources automatically
@st.cache_resource
def download_nltk_data():
    """Download required NLTK data files for text preprocessing."""
    try:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
    except Exception as e:
        st.warning(f"Error downloading NLTK data: {e}. Some NLP features may not work.")

download_nltk_data()

def preprocess_text(text, to_lower, remove_special, stopword_opt, use_lemmatization, use_stemming):
    """Clean and preprocess the input text based on user selections."""
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase conversion
    if to_lower:
        text = text.lower()
        
    # 2. Special character removal (keep only alphabets and spaces)
    if remove_special:
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
    # 3. Stopword removal
    if stopword_opt != "None":
        try:
            stop_words = set(stopwords.words('english'))
        except:
            stop_words = set()
            
        if stopword_opt == "Extended":
            # Add custom generic news words
            stop_words.update(['news', 'update', 'breaking', 'read', 'more', 'said', 'will'])
        elif stopword_opt == "Custom":
            # Load custom comma-separated words from session state
            custom_words = st.session_state.get('custom_stopwords', '')
            if custom_words:
                custom_set = {w.strip().lower() for w in custom_words.split(',')}
                stop_words.update(custom_set)
                
        # Filter tokens
        words = text.split()
        words = [w for w in words if w.lower() not in stop_words]
        text = " ".join(words)
        
    # 4. Lemmatization
    if use_lemmatization:
        lemmatizer = WordNetLemmatizer()
        words = text.split()
        words = [lemmatizer.lemmatize(w) for w in words]
        text = " ".join(words)
        
    # 5. Stemming (Usually chosen mutually exclusive with Lemmatization, but giving option)
    if use_stemming:
        stemmer = PorterStemmer()
        words = text.split()
        words = [stemmer.stem(w) for w in words]
        text = " ".join(words)
        
    return text

def initialize_session_state():
    """Initialize Streamlit session state variables to persist across reruns."""
    if 'model_trained' not in st.session_state:
        st.session_state['model_trained'] = False
        st.session_state['model'] = None
        st.session_state['vectorizer'] = None
        st.session_state['accuracy'] = 0.0
        st.session_state['cm'] = None
        st.session_state['preprocess_opts'] = None

def load_data(data_source):
    """Load dataset from default path or user upload."""
    if data_source == "Default (Fake.csv)":
        if os.path.exists("Fake.csv"):
            df = pd.read_csv("Fake.csv")
            st.sidebar.success("Loaded Default Dataset (Fake.csv)!")
            return df
        else:
            st.sidebar.error("Default dataset 'Fake.csv' not found. Please upload a dataset instead.")
            return None
    else:
        uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success("Dataset Uploaded Successfully!")
            return df
        return None

def main():
    initialize_session_state()
    
    # Applicaton Header
    st.title("📰 Fake News Detection Application")
    st.markdown("""
        Welcome to the **Interactive Fake News Detector**. This application utilizes **Natural Language Processing (NLP)** 
        and **Machine Learning** to classify news articles as *Fake* or *Real*. 
        
        Use the sidebar to configure the preprocessing steps, select a model, train it, and test it with your own news inputs!
    """)
    st.divider()

    # --- Sidebar: 1. Data Handling ---
    st.sidebar.header("1. Data Handling")
    data_source_opt = st.sidebar.radio("Select Dataset Source:", ("Default (Fake.csv)", "Upload Custom CSV"))
    
    df = load_data(data_source_opt)
    
    if df is not None:
        # Check for required columns
        req_cols = ['title', 'real']
        missing = [c for c in req_cols if c not in df.columns]
        
        if missing:
            st.error(f"Dataset is missing required columns: {missing}. Please ensure your dataset has 'title' and 'real' columns.")
        else:
            st.header("📊 Dataset Overview")
            
            # Convert label column 'real' from 0/1 to 'fake'/'real'
            # Handling potential existing string labels gracefully
            if df['real'].dtype in [np.int64, np.float64, int, float]:
                df['real_label'] = df['real'].map({0: 'fake', 1: 'real'})
            else:
                df['real_label'] = df['real'].astype(str).str.lower()
                
            st.write(f"**Total Records:** {len(df)}")
            
            # Show a sample of the initial text and the converted label
            cols_to_show = ['title', 'real_label']
            if 'source_do' in df.columns:
                cols_to_show.insert(1, 'source_do') # show source_do if available
            st.dataframe(df[cols_to_show].head(), use_container_width=True)
            
            # --- Sidebar: 2. NLP Preprocessing Options ---
            st.sidebar.header("2. NLP Preprocessing")
            to_lower = st.sidebar.checkbox("Convert to lowercase", value=True)
            remove_special = st.sidebar.checkbox("Remove special characters", value=True)
            
            stopword_opt = st.sidebar.selectbox("Stopword Removal Options", ("English", "Extended", "Custom", "None"))
            if stopword_opt == "Custom":
                st.session_state['custom_stopwords'] = st.sidebar.text_input("Enter comma-separated stopwords:", value="")
                
            use_lemmatization = st.sidebar.checkbox("Apply Lemmatization", value=True)
            use_stemming = st.sidebar.checkbox("Apply Stemming", value=False)
            
            # --- Sidebar: 3. Feature Engineering ---
            st.sidebar.header("3. Feature Engineering")
            combine_cols = False
            source_col = 'source_domain' if 'source_domain' in df.columns else 'source_do' if 'source_do' in df.columns else None
            
            if source_col:
                combine_cols = st.sidebar.checkbox(f'Combine "title" & "{source_col}"', value=False)
            else:
                st.sidebar.info("Additional source column not found. 'title' will be used exclusively.")

            # --- Sidebar: 4. Model Building ---
            st.sidebar.header("4. Model Selection")
            model_opt = st.sidebar.selectbox("Choose Classification Algorithm", ("Logistic Regression", "Naive Bayes"))
            
            # --- Main Action: Train Model ---
            if st.sidebar.button("Train Model", type="primary"):
                with st.spinner("Applying NLP Preprocessing & Training Model... This may take a moment."):
                    try:
                        # 1. Feature Engineering
                        X_raw = df['title'].fillna("")
                        if combine_cols and source_col:
                            X_raw = X_raw + " " + df[source_col].fillna("")
                            
                        # Target selection based on mapped values back to binary for sklearn
                        y = df['real_label'].map({'fake': 0, 'real': 1}).fillna(0).astype(int)
                        
                        # 2. NLP Preprocessing
                        X_processed = X_raw.apply(lambda x: preprocess_text(x, to_lower, remove_special, stopword_opt, use_lemmatization, use_stemming))
                        
                        # 3. Train-Test Split (80/20)
                        X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
                        
                        # 4. TF-IDF Vectorization
                        vectorizer = TfidfVectorizer(max_features=5000)
                        X_train_vec = vectorizer.fit_transform(X_train)
                        X_test_vec = vectorizer.transform(X_test)
                        
                        # 5. Model Training
                        if model_opt == "Logistic Regression":
                            # Use class_weight='balanced' to handle the dataset imbalance
                            model = LogisticRegression(max_iter=1000, class_weight='balanced')
                        else:
                            # Use fit_prior=False to prevent biasing towards the majority class (Real News)
                            model = MultinomialNB(fit_prior=False)
                            
                        model.fit(X_train_vec, y_train)
                        
                        # Inference for evaluation
                        y_pred = model.predict(X_test_vec)
                        acc = accuracy_score(y_test, y_pred)
                        cm = confusion_matrix(y_test, y_pred)
                        
                        # Store context to Session State to be reused globally
                        st.session_state['model_trained'] = True
                        st.session_state['model'] = model
                        st.session_state['vectorizer'] = vectorizer
                        st.session_state['accuracy'] = acc
                        st.session_state['cm'] = cm
                        st.session_state['preprocess_opts'] = {
                            'to_lower': to_lower,
                            'remove_special': remove_special,
                            'stopword_opt': stopword_opt,
                            'use_lemmatization': use_lemmatization,
                            'use_stemming': use_stemming
                        }
                    
                        st.sidebar.success("✅ Model built successfully!")
                    except Exception as e:
                        st.error(f"An error occurred during training: {e}")

    # st.divider()
    
    # --- 5. Evaluation Metrics (shown only if model is trained) ---
    if st.session_state.get('model_trained', False):
        st.header("📈 5. Evaluation Metrics")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.metric(label="Model Accuracy", value=f"{st.session_state['accuracy']*100:.2f}%")
        
        with col2:
            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(st.session_state['cm'], annot=True, fmt='d', cmap='Blues', 
                        xticklabels=['Fake (0)', 'Real (1)'], yticklabels=['Fake (0)', 'Real (1)'])
            plt.ylabel('Actual Label')
            plt.xlabel('Predicted Label')
            plt.title("Test Data Confusion Matrix")
            st.pyplot(fig)
            
        st.divider()
        
        # --- 6. Prediction Section ---
        st.header("🔮 6. Prediction Section")
        st.markdown("Test the trained model by entering a custom news headline below:")
        
        user_input = st.text_area("Enter News Headline/Content:", height=100, placeholder="e.g., Reports confirm that the new regulatory policy will take effect next month...")
        
        if st.button("Predict Fake/Real", type="primary"):
            if user_input.strip() == "":
                st.warning("⚠️ Please enter some text to predict.")
            else:
                opts = st.session_state['preprocess_opts']
                
                # Preprocess user input using the exact same configuration as training
                processed_input = preprocess_text(user_input, 
                                                opts['to_lower'], 
                                                opts['remove_special'], 
                                                opts['stopword_opt'], 
                                                opts['use_lemmatization'], 
                                                opts['use_stemming'])
                
                # Vectorize
                vec_input = st.session_state['vectorizer'].transform([processed_input])
                
                # Predict
                model = st.session_state['model']
                prediction = model.predict(vec_input)[0]
                probabilities = model.predict_proba(vec_input)[0]
                
                fake_prob = probabilities[0] * 100
                real_prob = probabilities[1] * 100
                
                st.subheader("Prediction Results")
                
                max_prob = max(fake_prob, real_prob)
                
                if max_prob < 60.0:
                    st.warning("### Prediction: **UNCERTAIN / UNRELATED TEXT** 🤷‍♂️")
                    st.markdown(f"**Confidence is too low ({max_prob:.2f}%) to make a reliable prediction.**")
                    st.markdown("*This usually happens when the text is too short, doesn't contain news-related vocabulary, or is completely unrelated to the training data.*")
                    st.progress(int(max_prob))
                elif prediction == 1:
                    st.success("### Prediction: **REAL NEWS** ✅")
                    st.markdown(f"**Confidence Score:** {real_prob:.2f}%")
                    st.progress(int(real_prob))
                else:
                    st.error("### Prediction: **FAKE NEWS** ❌")
                    st.markdown(f"**Confidence Score:** {fake_prob:.2f}%")
                    st.progress(int(fake_prob))

if __name__ == "__main__":
    main()
