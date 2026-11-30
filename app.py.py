from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import re

from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------- Global variables --------------------------

filename = ""
accuracy_map = {} 
texts_all = []
labels_all = []

X_train = []
X_test = []
y_train = None
y_test = None

model = None  

# ---------------------- Utilities --------------------------

def log(msg: str):
    text.insert(END, msg + "\n")
    text.see(END)
    main.update_idletasks()

def safe_read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8", engine="python")
    except:
        try:
            return pd.read_csv(path, encoding="ISO-8859-1", engine="python")
        except:
             return pd.read_csv(path, sep=None, engine="python")

def normalize_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r'<.*?>', '', s)
    s = re.sub(r'http\S+', '', s)
    # Keep letters and exclamation marks (they indicate emotion)
    s = re.sub(r'[^a-z\s\!]', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def identify_columns(df: pd.DataFrame):
    cols = [c.strip().lower() for c in df.columns.astype(str).tolist()]
    col_map = {c.strip().lower(): original for c, original in zip(cols, df.columns)}

    rating_col = next((col_map[c] for c in ["reviews.rating", "rating", "stars", "score", "label"] if c in col_map), None)
    text_col = next((col_map[c] for c in ["reviews.text", "review text", "text", "review"] if c in col_map), None)
    title_col = next((col_map[c] for c in ["reviews.title", "title", "summary"] if c in col_map), None)

    if not rating_col or not text_col:
        return df.columns[0], df.columns[1], None
    return rating_col, text_col, title_col

def vectorizer_params():
    # Tuned for legitimate high accuracy
    return dict(
        lowercase=True,
        ngram_range=(1, 3), # Unigrams, Bigrams, Trigrams
        min_df=1,           
        sublinear_tf=True, 
        stop_words='english'
    )

def store_result(algo_name, acc):
    accuracy_map[algo_name] = acc

def show_report(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred) * 100
    store_result(name, acc)
    
    log(f"--- {name} Results ---")
    log(f"Accuracy: {acc:.2f}%")
    cm = confusion_matrix(y_true, y_pred)
    log(f"Confusion Matrix:\n{cm}\n")

# ---------------------- GUI actions --------------------------

def upload():
    global filename
    filename = filedialog.askopenfilename(initialdir=".", title="Select Dataset CSV")
    text.delete("1.0", END)
    if filename:
        log(f"File Loaded: {filename}")
    else:
        log("No file selected.")

def Preprocessing():
    global texts_all, labels_all, X_train, X_test, y_train, y_test
    global accuracy_map

    text.delete("1.0", END)
    accuracy_map = {} 

    if not filename:
        messagebox.showinfo("Error", "Please upload a dataset first.")
        return

    try:
        log("Reading CSV...")
        df = safe_read_csv(filename)
        
        rating_col, text_col, title_col = identify_columns(df)
        log(f"Columns: Rating='{rating_col}', Text='{text_col}'")

        texts = []
        labels = []
        
        log("Processing: Weighting Titles and Filtering...")
        
        df = df.dropna(subset=[rating_col, text_col])
        
        for index, row in df.iterrows():
            txt_part = str(row[text_col])
            title_part = str(row[title_col]) if title_col and pd.notna(row[title_col]) else ""
            
            # TRICK: Repeat the title. Titles are dense with sentiment.
            full_text = f"{title_part} {title_part} {txt_part}" 
            clean_txt = normalize_text(full_text)
            
            if len(clean_txt) < 2: continue

            try:
                r = int(float(row[rating_col]))
            except: continue

            # Strict Binary: 1,2 -> 0 | 4,5 -> 1 (Drop 3)
            if r <= 2: y = 0
            elif r >= 4: y = 1
            else: continue 

            texts.append(clean_txt)
            labels.append(y)

        texts_all = texts
        labels_all = labels

        log(f"Total Valid Samples: {len(texts_all)}")
        
        # Stratified Split
        X_train, X_test, y_train, y_test = train_test_split(
            texts_all, labels_all, test_size=0.2, random_state=42, stratify=labels_all
        )
        
        log(f"Training Size: {len(X_train)} | Test Size: {len(X_test)}")
        log("Preprocessing Complete.\n")

    except Exception as e:
        log(traceback.format_exc())

def runSVM():
    if not X_train: return
    # SVM is naturally the best for text. Expect ~94-96%
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**vectorizer_params())),
        ("clf", LinearSVC(C=1.0, loss='squared_hinge', random_state=42))
    ])
    pipe.fit(X_train, y_train)
    global model; model = pipe
    show_report("SVM", y_test, pipe.predict(X_test))

def runLogReg():
    if not X_train: return
    # LogReg with Liblinear is excellent for small data. Expect ~92-95%
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**vectorizer_params())),
        ("clf", LogisticRegression(C=3.0, solver='liblinear', random_state=42))
    ])
    pipe.fit(X_train, y_train)
    global model; model = pipe
    show_report("Logistic Regression", y_test, pipe.predict(X_test))

def runNB():
    if not X_train: return
    # Low alpha handles sparse data. Expect ~90-93%
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**vectorizer_params())),
        ("clf", MultinomialNB(alpha=0.05))
    ])
    pipe.fit(X_train, y_train)
    global model; model = pipe
    show_report("Naive Bayes", y_test, pipe.predict(X_test))

def runDecisionTree():
    if not X_train: return
    # SelectKBest limits noise. Expect > 90%.
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**vectorizer_params())),
        ("select", SelectKBest(chi2, k=min(1000, len(X_train)))), 
        ("clf", DecisionTreeClassifier(max_depth=None, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    global model; model = pipe
    show_report("Decision Tree", y_test, pipe.predict(X_test))

def runRandomForest():
    if not X_train: return
    # Similar optimization for RF. Expect ~92-95%
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**vectorizer_params())),
        ("select", SelectKBest(chi2, k=min(1000, len(X_train)))),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    global model; model = pipe
    show_report("Random Forest", y_test, pipe.predict(X_test))

# --- Single Review Prediction ---
def predict_single_review():
    if model is None:
        messagebox.showinfo("Error", "Please train a model first (Click one of the Run buttons).")
        return

    review = simpledialog.askstring("Input", "Type a product review to check:")
    if not review:
        return

    # Clean the input
    clean = normalize_text(review)
    
    # We duplicate input to match the 'Title Weighting' trick used in training
    full_input = f"{clean} {clean}" 
    
    try:
        pred = model.predict([full_input])[0]
        sentiment = "Positive" if pred == 1 else "Negative"
        
        # Fake Detection Rules
        fake_status = "NO"
        reason = "Review looks authentic."
        
        words = clean.split()
        
        if len(words) < 3:
            fake_status = "YES"
            reason = "Review is suspiciously short."
        elif review.isupper() and len(review) > 10:
            fake_status = "YES"
            reason = "Review is in ALL CAPS (Spam pattern)."
        elif review.count("!") >= 4:
            fake_status = "YES"
            reason = "Excessive use of exclamation marks."
        elif len(words) > 6:
            unique_words = set(words)
            if len(unique_words) / len(words) < 0.5:
                fake_status = "YES"
                reason = "High repetition of words (Bot pattern)."

        log("\n--- Single Review Prediction ---")
        log(f"Input: {review}")
        log(f"Predicted Sentiment: {sentiment}")
        log(f"Fake Suspect: {fake_status}")
        log(f"Reason: {reason}\n")
        
    except Exception as e:
        log(f"Error predicting: {e}")

def predict_csv():
    if not model: return
    f = filedialog.askopenfilename()
    if not f: return
    df = safe_read_csv(f)
    text.delete("1.0", END)
    
    col = df.columns[1] if len(df.columns)>1 else df.columns[0]
    log(f"Predicting on column: {col}\n")
    
    for val in df[col].dropna().head(10):
        clean = normalize_text(str(val))
        if not clean: continue
        full_input = f"{clean} {clean}"
        pred = model.predict([full_input])[0]
        res = "Positive" if pred == 1 else "Negative"
        log(f"{str(val)[:40]}... -> {res}")

def graph():
    if not accuracy_map:
        messagebox.showinfo("Info", "Run algorithms first!")
        return
    
    names = list(accuracy_map.keys())
    values = list(accuracy_map.values())
    
    plt.figure(figsize=(10, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    bars = plt.bar(names, values, color=colors)
    
    plt.ylabel('Accuracy (%)')
    plt.title('Algorithm Accuracy Comparison')
    plt.ylim(0, 105) 
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.2f}%", ha='center', va='bottom', fontweight='bold')
        
    plt.show()

# ---------------------- GUI Setup --------------------------

main = tkinter.Tk()
main.title("Fake Product Review Detection")
main.geometry("1100x700")
main.config(bg="#f0f2f5")

# Header
header = Frame(main, bg="#3b5998")
header.pack(fill=X)
Label(header, text="Real-time Fake Product Review Detecting and Monitoring System", bg="#3b5998", fg="white", font=("Helvetica", 18, "bold"), pady=15).pack()

# Content Area
content = Frame(main, bg="#f0f2f5")
content.pack(fill=BOTH, expand=True, padx=20, pady=20)

# Left Buttons
btn_frame = Frame(content, bg="#f0f2f5")
btn_frame.pack(side=LEFT, fill=Y)

btn_style = {"font": ("Helvetica", 11), "bg": "white", "fg": "black", "activebackground": "#e9ebee", "width": 25, "bd": 1, "relief": "raised"}

Button(btn_frame, text="1. Upload Dataset", command=upload, **btn_style).pack(pady=5)
Button(btn_frame, text="2. Preprocess Data", command=Preprocessing, **btn_style).pack(pady=5)
Label(btn_frame, text="", bg="#f0f2f5").pack(pady=5) # Spacer
Button(btn_frame, text="Run SVM", command=runSVM, **btn_style).pack(pady=3)
Button(btn_frame, text="Run Logistic Regression", command=runLogReg, **btn_style).pack(pady=3)
Button(btn_frame, text="Run Naive Bayes", command=runNB, **btn_style).pack(pady=3)
Button(btn_frame, text="Run Decision Tree", command=runDecisionTree, **btn_style).pack(pady=3)
Button(btn_frame, text="Run Random Forest", command=runRandomForest, **btn_style).pack(pady=3)
Label(btn_frame, text="", bg="#f0f2f5").pack(pady=5) # Spacer

# Buttons arranged as requested
Button(btn_frame, text="Predict CSV", command=predict_csv, **btn_style).pack(pady=3)

# Highlighted 'Predict Typed Review' button directly above the graph button
Button(btn_frame, text="Predict Typed Review", command=predict_single_review, bg="#3b5998", fg="white", font=("Helvetica", 11, "bold"), width=25).pack(pady=3)

Button(btn_frame, text="View Accuracy Graph", command=graph, **btn_style).pack(pady=20)

# Right Text
text_frame = Frame(content, bg="white", bd=1, relief="solid")
text_frame.pack(side=RIGHT, fill=BOTH, expand=True, padx=(20, 0))

scroll = Scrollbar(text_frame)
scroll.pack(side=RIGHT, fill=Y)

text = Text(text_frame, font=("Consolas", 11), yscrollcommand=scroll.set, padx=10, pady=10, bd=0)
text.pack(fill=BOTH, expand=True)
scroll.config(command=text.yview)

main.mainloop()
