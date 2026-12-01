
# Q1. Build a Labelled Healthcare Dataset

!pip -q install pandas scikit-learn nltk gradio matplotlib seaborn

import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

data = {
    "query": [
        # Diabetes Basics
        "What is diabetes?",
        "Explain type 1 diabetes.",
        "What is type 2 diabetes?",
        "How does diabetes affect the body?",
        "What is insulin resistance?",
        "Can diabetes be managed?",

        # Risk Factors
        "What causes diabetes?",
        "Is diabetes hereditary?",
        "Can obesity increase diabetes risk?",
        "Does family history affect diabetes?",
        "Who is at risk of developing diabetes?",
        "Can lack of exercise cause diabetes?",

        # Symptoms
        "What are the symptoms of diabetes?",
        "Why do diabetic patients feel thirsty?",
        "Why do I urinate frequently?",
        "Can diabetes cause blurred vision?",
        "Why do diabetic patients feel tired?",
        "What are the early signs of diabetes?",

        # Emergency
        "What should I do during severe low blood sugar?",
        "What happens if blood sugar becomes extremely high?",
        "What are the signs of diabetic ketoacidosis?",
        "What should I do if a diabetic person faints?",
        "What should I do if a diabetic person has a seizure?",
        "When should a diabetic patient seek emergency care?",

        # Glucose Monitoring
        "How can I check my blood sugar?",
        "What is a glucose meter?",
        "When should blood glucose be monitored?",
        "What is HbA1c?",
        "What does a blood sugar reading mean?",
        "How does a continuous glucose monitor work?",

        # Nutrition
        "What foods are suitable for diabetes?",
        "Should diabetic patients avoid sugary drinks?",
        "Can a diabetic person eat fruits?",
        "Why is a balanced diet important for diabetes?",
        "What are carbohydrates?",
        "How does fiber help manage blood sugar?",

        # Medication
        "What is insulin used for?",
        "What is metformin?",
        "Why do diabetic patients take medication?",
        "What are common diabetes medicines?",
        "Can I stop taking diabetes medicine?",
        "Why is it important to follow medication instructions?",

        # Daily Management
        "Can exercise help control diabetes?",
        "How much physical activity is recommended?",
        "Why is sleep important for diabetes?",
        "How can I manage diabetes daily?",
        "Why should diabetic patients check their feet?",
        "How can stress affect blood sugar?"
    ],

    "intent": [
        "diabetes_basics"] * 6 +
        ["risk_factors"] * 6 +
        ["symptoms"] * 6 +
        ["emergency"] * 6 +
        ["glucose_monitoring"] * 6 +
        ["nutrition"] * 6 +
        ["medication"] * 6 +
        ["daily_management"] * 6
}

df = pd.DataFrame(data)

print("Healthcare Dataset:")
print(df)

print("\nTotal Queries:", len(df))
print("\nIntent Distribution:")
print(df['intent'].value_counts())


# Q2. Create a Hierarchical Intent Taxonomy

taxonomy = {
    "General Information": {
        "Diabetes Basics": "diabetes_basics",
        "Risk Factors": "risk_factors"
    },

    "Symptoms and Safety": {
        "Symptoms": "symptoms",
        "Emergency Care": "emergency"
    },

    "Monitoring and Management": {
        "Glucose Monitoring": "glucose_monitoring",
        "Daily Management": "daily_management"
    },

    "Treatment and Lifestyle": {
        "Nutrition": "nutrition",
        "Medication": "medication"
    }
}

print("\nINTENT TAXONOMY")

for main_category, subcategories in taxonomy.items():
    print("\n", main_category)

    for subcategory, intent in subcategories.items():
        print("   -", subcategory, ":", intent)


# Q3. Identify Domain Concepts and Relationships

concepts = {
    "Diabetes": "A condition involving problems with blood glucose regulation.",
    "Insulin": "A hormone that helps glucose enter body cells.",
    "Glucose": "A type of sugar used by the body for energy.",
    "Pancreas": "An organ that produces insulin.",
    "Blood Sugar": "The amount of glucose present in blood.",
    "HbA1c": "A test reflecting average blood glucose over approximately three months.",
    "Hypoglycemia": "Abnormally low blood glucose.",
    "Hyperglycemia": "Abnormally high blood glucose.",
    "Carbohydrates": "Nutrients that are broken down into glucose.",
    "Metformin": "A medicine commonly used to manage type 2 diabetes."
}

relationships = [
    ("Pancreas", "produces", "Insulin"),
    ("Insulin", "helps regulate", "Blood Sugar"),
    ("Glucose", "is measured as", "Blood Sugar"),
    ("Diabetes", "affects", "Blood Sugar"),
    ("Diabetes", "involves", "Insulin"),
    ("HbA1c", "measures", "average Blood Sugar"),
    ("Hypoglycemia", "means", "low Blood Sugar"),
    ("Hyperglycemia", "means", "high Blood Sugar"),
    ("Carbohydrates", "can increase", "Blood Sugar"),
    ("Metformin", "is used to manage", "Type 2 Diabetes"),
    ("Pancreas", "is involved in", "Diabetes"),
    ("Insulin", "helps glucose enter", "Body Cells")
]

print("\nDOMAIN CONCEPTS")

for concept, description in concepts.items():
    print(concept, ":", description)

print("\nDOMAIN RELATIONSHIPS")

for relation in relationships:
    print(relation[0], relation[1], relation[2])

print("\nTotal Concepts:", len(concepts))
print("Total Relationships:", len(relationships))


# Q4. NLP Preprocessing

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):

    text = text.lower()

    tokens = re.findall(r'\b[a-z]+\b', text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(tokens)


df["processed_query"] = df["query"].apply(preprocess)

print("\nOriginal and Processed Queries:")
print(df[["query", "processed_query"]])


# Q5. TF-IDF and Logistic Regression Classifier

X = df["processed_query"]
y = df["intent"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

vectorizer = TfidfVectorizer(ngram_range=(1, 2))

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

print("\nModel Training Completed Successfully!")


# Q6. Evaluate the Classification Model

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average='weighted', zero_division=0
)

recall = recall_score(
    y_test, y_pred, average='weighted', zero_division=0
)

f1 = f1_score(
    y_test, y_pred, average='weighted', zero_division=0
)

print("\nMODEL EVALUATION")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.xlabel("Predicted Intent")
plt.ylabel("Actual Intent")
plt.title("Confusion Matrix")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()


# Q7. Create a Domain-Specific Knowledge Base

knowledge_base = {

    "diabetes_basics":
    "Diabetes is a chronic condition that affects how the body regulates blood glucose. The main types include type 1 and type 2 diabetes. Medical professionals can help determine the appropriate management plan.",

    "risk_factors":
    "Risk factors for type 2 diabetes include family history, excess body weight, physical inactivity and certain health conditions. Having a risk factor does not mean that someone will definitely develop diabetes.",

    "symptoms":
    "Common diabetes symptoms include increased thirst, frequent urination, fatigue, blurred vision and unexplained weight changes. Consult a healthcare professional for proper assessment.",

    "emergency":
    "Severe blood glucose problems can be dangerous. If someone is unconscious, having a seizure, unable to swallow or experiencing difficulty breathing, contact emergency medical services immediately. Do not give food or drink to an unconscious person.",

    "glucose_monitoring":
    "Blood glucose can be monitored using a glucose meter or continuous glucose monitor (CGM). HbA1c provides an estimate of average blood glucose over approximately three months. Follow the monitoring schedule recommended by your healthcare professional.",

    "nutrition":
    "A diabetes-friendly eating pattern can include vegetables, whole grains, fiber-rich foods, lean proteins and appropriate portions. Limit sugary drinks and discuss an individual meal plan with a registered dietitian or healthcare professional.",

    "medication":
    "Diabetes medicines include insulin and oral medicines such as metformin. The appropriate treatment depends on the individual's condition. Never start, stop or change medication dosage without consulting a healthcare professional.",

    "daily_management":
    "Daily diabetes management may include appropriate physical activity, balanced nutrition, regular glucose monitoring, adequate sleep, stress management and routine medical checkups."
}

print("\nHEALTHCARE KNOWLEDGE BASE")

for intent, information in knowledge_base.items():
    print("\n", intent)
    print(information)


# Q8. Implement Reasoning and Safety Rules

emergency_keywords = [
    "unconscious",
    "seizure",
    "passed out",
    "fainted",
    "unresponsive",
    "cannot wake",
    "can't wake",
    "difficulty breathing",
    "trouble breathing",
    "severe confusion",
    "fruity breath",
    "vomiting and breathing"
]

domain_keywords = [
    "diabetes", "diabetic", "glucose", "sugar",
    "insulin", "blood", "hypoglycemia",
    "hyperglycemia", "hba1c", "metformin",
    "carbohydrate", "nutrition", "medicine",
    "medication", "exercise", "pancreas",
    "thirst", "urination", "ketone", "feet",
    "glucose meter", "cgm", "low", "high"
]

def emergency_check(query):

    query = query.lower()

    for keyword in emergency_keywords:
        if keyword in query:
            return True

    return False


def get_assistant_response(query):

    clean_query = preprocess(query)

    # Rule 1: Emergency escalation
    if emergency_check(query):
        return (
            "EMERGENCY ALERT\n\n"
            "This may indicate a serious medical emergency. "
            "Contact emergency medical services immediately. "
            "Do not delay emergency care while using this assistant."
        )

    # Rule 2: Unsupported query handling
    if not any(word in query.lower() for word in domain_keywords):
        return (
            "This assistant is designed to answer diabetes-related "
            "healthcare questions. Please ask a question related "
            "to diabetes, blood glucose, nutrition or medication."
        )

    # Rule 3: Low-confidence handling
    if len(clean_query.split()) < 2:
        return (
            "I could not understand your question clearly. "
            "Please provide more details so I can identify "
            "your healthcare query."
        )

    query_vector = vectorizer.transform([clean_query])

    probabilities = model.predict_proba(query_vector)[0]

    best_index = np.argmax(probabilities)

    confidence = probabilities[best_index]

    predicted_intent = model.classes_[best_index]

    # Rule 4: Confidence threshold
    if confidence < 0.30:
        return (
            "I am not sufficiently confident about your question. "
            "Please rephrase it or consult a healthcare professional."
        )

    # Rule 5: Medication safety
    medication_keywords = [
        "dose", "dosage", "increase",
        "decrease", "stop", "double"
    ]

    if (
        predicted_intent == "medication"
        and any(word in query.lower() for word in medication_keywords)
    ):
        return (
            "Medication Safety Alert:\n"
            "Do not change, stop or increase your diabetes medication "
            "without consulting your doctor or pharmacist."
        )

    # Rule 6: Knowledge retrieval
    answer = knowledge_base[predicted_intent]

    return (
        "Identified Intent: " + predicted_intent +
        "\nConfidence: " + str(round(confidence * 100, 2)) + "%" +
        "\n\nHealthcare Information:\n" + answer +
        "\n\nNote: This is general educational information, "
        "not a medical diagnosis."
    )


# Q9. Integrate NLP, Classification and Knowledge Retrieval

def diabetes_assistant(query):

    print("\nUSER QUERY:", query)

    response = get_assistant_response(query)

    print("\nASSISTANT RESPONSE:")
    print(response)

    return response


# Q10. Test the Assistant and Deploy Interactive Interface

test_queries = [

    # Queries belonging to each defined intent
    "What is type 1 diabetes?",
    "Can family history increase diabetes risk?",
    "Why do diabetic people feel thirsty?",
    "What should I do if a diabetic person has a seizure?",
    "How can I check my glucose levels?",
    "What foods should diabetic patients eat?",
    "What is insulin used for?",
    "Can exercise help manage diabetes?",

    # Differently worded query
    "I feel thirsty all the time and keep visiting the bathroom.",

    # Unsupported query
    "Who won the latest football match?",

    # Low-confidence query
    "Diabetes?",

    # Emergency query
    "My father has diabetes and is unconscious."
]

print("\nASSISTANT TESTING")

for query in test_queries:
    print("\n================================")
    diabetes_assistant(query)


# Interactive Gradio Interface

def chat(message, history):

    if not message.strip():
        return "Please enter a question."

    return get_assistant_response(message)


demo = gr.ChatInterface(
    fn=chat,
    title="Diabetes Care Information Assistant",
    description=(
        "Ask questions about diabetes, symptoms, "
        "blood glucose, nutrition, medication and daily management. "
        "This assistant provides general educational information "
        "and does not replace professional medical advice."
    ),
    examples=[
        "What is diabetes?",
        "What are the symptoms of diabetes?",
        "How can I monitor blood glucose?",
        "What foods are suitable for diabetes?",
        "What is insulin?",
        "Can exercise help manage diabetes?"
    ]
)

demo.launch(share=True)
