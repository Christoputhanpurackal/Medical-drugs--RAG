import pandas as pd
import wikipedia
import difflib
import re
from langdetect import detect
from deep_translator import GoogleTranslator

from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

# ==============================
# LOAD DATASET (Load Once)
# ==============================

df = pd.read_csv("DrugData.csv")
df = df.fillna("Not Available")

for col in df.select_dtypes(include=['object', 'string']).columns:
    df[col] = df[col].str.strip()

df = df.head(500)

drug_names = df['Drug Name'].str.lower().tolist()

# ==============================
# BRAND MAPPING
# ==============================

brand_to_generic = {
    "dolo": "paracetamol",
    "dolo 650": "paracetamol",
    "crocin": "paracetamol",
    "calpol": "paracetamol",
    "tylenol": "paracetamol"
}

# ==============================
# BUILD VECTORSTORE (Load Once)
# ==============================

documents = []

for _, row in df.iterrows():
    text = f"""
Drug Name: {row['Drug Name']}
Generic Name: {row['Generic Name']}
Drug Class: {row['Drug Class']}
Dosage Form: {row['Dosage Form']}
Strength: {row['Strength']}
Route of Administration: {row['Route of Administration']}

Mechanism of Action:
{row['Mechanism of Action']}

Side Effects:
{row['Side Effects']}

Contraindications:
{row['Contraindications']}

Interactions:
{row['Interactions']}

Warnings and Precautions:
{row['Warnings and Precautions']}
"""
    documents.append(text)

docs = [Document(page_content=doc) for doc in documents]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(docs, embeddings)

llm = ChatOllama(model="llama3", temperature=0.2)

# ==============================
# LANGUAGE HANDLING
# ==============================

def is_non_english_script(text):
    for char in text:
        if ord(char) > 127:
            return True
    return False

def detect_language(text):
    if not is_non_english_script(text):
        return "en"
    try:
        return detect(text)
    except:
        return "en"

def translate_to_english(text):
    try:
        return GoogleTranslator(source='auto', target='en').translate(text)
    except:
        return text

def translate_from_english(text, target_lang):
    try:
        if target_lang == "en":
            return text
        return GoogleTranslator(source='auto', target=target_lang).translate(text)
    except:
        return text

# ==============================
# RETRIEVAL FUNCTIONS
# ==============================

def get_drug_context(drug_name):
    filtered_df = df[df['Drug Name'].str.lower() == drug_name]
    row = filtered_df.iloc[0]

    return f"""
Drug Name: {row['Drug Name']}
Generic Name: {row['Generic Name']}
Drug Class: {row['Drug Class']}
Dosage Form: {row['Dosage Form']}
Strength: {row['Strength']}
Route of Administration: {row['Route of Administration']}

Mechanism of Action:
{row['Mechanism of Action']}

Side Effects:
{row['Side Effects']}

Contraindications:
{row['Contraindications']}

Interactions:
{row['Interactions']}

Warnings and Precautions:
{row['Warnings and Precautions']}
"""

def find_exact_or_brand(query):
    query_lower = query.lower()

    for brand, generic in brand_to_generic.items():
        if brand in query_lower:
            return generic

    for name in drug_names:
        if name in query_lower:
            return name

    return None

def get_fuzzy_match(query):
    matches = difflib.get_close_matches(query.lower(), drug_names, n=1, cutoff=0.6)
    return matches[0] if matches else None

def fetch_from_wikipedia(query):
    try:
        cleaned = re.sub(r"(why|what|used for|tell me|about|is|the)", "", query.lower())
        return wikipedia.summary(cleaned.strip(), sentences=5)
    except:
        return None

def retrieve_drug_info(query):
    match = find_exact_or_brand(query)
    if match:
        return get_drug_context(match), 1.0

    fuzzy = get_fuzzy_match(query)
    if fuzzy:
        return get_drug_context(fuzzy), 0.7

    wiki = fetch_from_wikipedia(query)
    if wiki:
        return wiki, 0.4

    return None, 0.0

# ==============================
# MAIN ENTRY FUNCTION FOR API
# ==============================

def ask_drug_question(query: str):

    user_lang = detect_language(query)

    if user_lang != "en":
        query_en = translate_to_english(query)
    else:
        query_en = query

    context, confidence = retrieve_drug_info(query_en)

    if context is None:
        return {
            "error": "Drug not found",
            "confidence": 0.0
        }

    prompt = f"""
You are a professional medical drug information assistant.

Using ONLY the provided context, generate a structured answer with:

1. What the medicine is used for
2. How it works
3. Common side effects
4. How to take it
5. Important precautions

Always end with:
"This information is for educational purposes only. Please consult a licensed physician."

Context:
{context}

Question:
{query_en}
"""

    answer_en = llm.invoke(prompt).content
    final_answer = translate_from_english(answer_en, user_lang)

    return {
        "answer": final_answer,
        "confidence": confidence
    }