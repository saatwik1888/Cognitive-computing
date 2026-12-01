import re
import nltk
import numpy as np
import matplotlib.pyplot as plt

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.probability import FreqDist
from nltk.stem import PorterStemmer, WordNetLemmatizer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('vader_lexicon')

# Q1. Text Preprocessing

text = """Artificial Intelligence is changing the world through smart technology.
It helps people solve problems, automate tasks, and make better decisions.
Machine learning allows computers to learn from data and improve over time.
AI is used in healthcare, education, business, and transportation.
In the future, artificial intelligence will make our lives easier and more efficient."""

# Convert text to lowercase and remove punctuation
clean_text = re.sub(r'[^\w\s]', '', text.lower())
print("Cleaned Text:", clean_text)

# Tokenize into words and sentences
words = word_tokenize(clean_text)
sentences = sent_tokenize(text)

print("Word Tokens:", words)
print("Sentence Tokens:", sentences)

# Compare split() and word_tokenize()
print("Using split():", clean_text.split())
print("Using word_tokenize():", word_tokenize(text))

# Remove stopwords
stop_words = set(stopwords.words('english'))
filtered_words = [word for word in words if word not in stop_words]

print("After removing stopwords:", filtered_words)

# Word frequency distribution
fdist = FreqDist(filtered_words)
print("Word Frequency:", fdist)
fdist.plot(10, title="Word Frequency Distribution")


# Q2. Stemming and Lemmatization

# Extract words containing only alphabets
alpha_words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
print("Alphabetic Words:", alpha_words)

# Remove stopwords
filtered_words = [word for word in alpha_words if word not in stop_words]
print("Filtered Words:", filtered_words)

# Porter Stemming
stemmer = PorterStemmer()
stemmed_words = [stemmer.stem(word) for word in filtered_words]
print("Stemmed Words:", stemmed_words)

# Lemmatization
lemmatizer = WordNetLemmatizer()
lemmatized_words = [lemmatizer.lemmatize(word) for word in filtered_words]
print("Lemmatized Words:", lemmatized_words)

print("Stemming removes word endings, while lemmatization converts words into their meaningful base forms.")


# Q3. Bag of Words and TF-IDF

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

texts = [
    "Artificial intelligence is transforming modern technology and business.",
    "Machine learning helps computers analyze data and make predictions.",
    "Technology is improving healthcare through intelligent computer systems."
]

# Bag of Words
cv = CountVectorizer()
bow = cv.fit_transform(texts)

print("Bag of Words:")
print(bow.toarray())
print("Features:", cv.get_feature_names_out())

# TF-IDF
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(texts)

feature_names = tfidf.get_feature_names_out()

print("TF-IDF Matrix:")
print(tfidf_matrix.toarray())

# Display top 3 keywords from each text
for i in range(len(texts)):
    scores = tfidf_matrix[i].toarray()[0]
    top_indices = scores.argsort()[-3:][::-1]

    print("Text", i + 1, "Top 3 Keywords:")
    for index in top_indices:
        print(feature_names[index], scores[index])


# Q4. Text Similarity

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

text1 = """Artificial intelligence helps computers learn from data.
It is used in healthcare and education to improve services.
Machine learning is an important part of artificial intelligence."""

text2 = """Blockchain is a digital technology used to store information securely.
It provides transparency and protects digital transactions.
Blockchain is widely used in finance and cryptocurrency."""

# Preprocess and tokenize both texts
text1_clean = re.sub(r'[^\w\s]', '', text1.lower())
text2_clean = re.sub(r'[^\w\s]', '', text2.lower())

tokens1 = word_tokenize(text1_clean)
tokens2 = word_tokenize(text2_clean)

print("Text 1 Tokens:", tokens1)
print("Text 2 Tokens:", tokens2)

# Jaccard Similarity
set1 = set(tokens1)
set2 = set(tokens2)

jaccard = len(set1.intersection(set2)) / len(set1.union(set2))
print("Jaccard Similarity:", jaccard)

# Cosine Similarity
vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform([text1, text2])

cosine = cosine_similarity(vectors[0], vectors[1])
print("Cosine Similarity:", cosine[0][0])

print("Jaccard measures common unique words, while cosine similarity compares the TF-IDF vectors.")


# Q5. Sentiment Analysis and Word Cloud

from nltk.sentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud

reviews = [
    "This smartphone has an excellent camera and amazing battery life.",
    "The phone is terrible and its performance is very disappointing.",
    "The phone is average and works as expected."
]

sia = SentimentIntensityAnalyzer()

positive_reviews = []

for review in reviews:
    sentiment = sia.polarity_scores(review)
    compound = sentiment['compound']

    if compound >= 0.05:
        label = "Positive"
        positive_reviews.append(review)

    elif compound <= -0.05:
        label = "Negative"

    else:
        label = "Neutral"

    print("Review:", review)
    print("Sentiment Scores:", sentiment)
    print("Classification:", label)

# Generate Word Cloud for positive reviews
positive_text = " ".join(positive_reviews)

wordcloud = WordCloud(
    width=800,
    height=400,
    background_color='white'
).generate(positive_text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("Positive Reviews Word Cloud")
plt.show()


# Q6. Text Generation using LSTM

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

training_text = """
Artificial intelligence is changing the world.
Technology helps people solve problems and improve their lives.
Machine learning allows computers to learn from data.
Artificial intelligence is used in healthcare and education.
Computers can analyze information and make useful predictions.
Technology continues to improve every day.
Artificial intelligence makes machines smarter and more efficient.
Machine learning is an important part of modern technology.
"""

# Tokenize text
tokenizer = Tokenizer()
tokenizer.fit_on_texts([training_text])

total_words = len(tokenizer.word_index) + 1
print("Total Words:", total_words)

# Create input sequences
input_sequences = []

for line in training_text.split('.'):
    sequence = tokenizer.texts_to_sequences([line])[0]

    for i in range(2, len(sequence) + 1):
        input_sequences.append(sequence[:i])

# Pad sequences
max_sequence_len = max(len(seq) for seq in input_sequences)

input_sequences = pad_sequences(
    input_sequences,
    maxlen=max_sequence_len,
    padding='pre'
)

# Separate input and output
X = input_sequences[:, :-1]
y = input_sequences[:, -1]

# Build LSTM model
model = Sequential()
model.add(Embedding(total_words, 50))
model.add(LSTM(100))
model.add(Dense(total_words, activation='softmax'))

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# Train the model
model.fit(X, y, epochs=100, verbose=0)

# Generate new text
def generate_text(seed_text, next_words):
    for _ in range(next_words):
        sequence = tokenizer.texts_to_sequences([seed_text])[0]

        sequence = pad_sequences(
            [sequence],
            maxlen=max_sequence_len - 1,
            padding='pre'
        )

        predicted = model.predict(sequence, verbose=0)
        predicted_word_index = np.argmax(predicted)

        output_word = ""

        for word, index in tokenizer.word_index.items():
            if index == predicted_word_index:
                output_word = word
                break

        if output_word == "":
            break

        seed_text += " " + output_word

    return seed_text

print("Generated Text 1:", generate_text("artificial intelligence", 5))
print("Generated Text 2:", generate_text("machine learning", 5))
print("Generated Text 3:", generate_text("technology helps", 5))
