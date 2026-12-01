import pandas as pd
import re

# Q1. Build Personalized Knowledge Base

fixed_entries = [
    {
        "question": "what is the annual fee",
        "answer": "The annual fee is Rs 500.",
        "keywords": ["fee", "cost", "price", "charge"],
        "category": "billing"
    },
    {
        "question": "how to reset password",
        "answer": "Go to Settings > Reset Password.",
        "keywords": ["password", "reset", "login"],
        "category": "account"
    },
    {
        "question": "what are your working hours",
        "answer": "We are open 9 AM to 5 PM.",
        "keywords": ["hours", "timing", "open time"],
        "category": "general"
    },
    {
        "question": "how can i pay the fee",
        "answer": "You can pay using UPI, card, or net banking.",
        "keywords": ["pay", "payment", "upi", "fee"],
        "category": "billing"
    }
]

roll_no = input("Enter your college roll number: ")
last_two = roll_no[-2:]

categories = ["billing", "account", "general"]

for digit in last_two:
    category = categories[int(digit) % 3]

    if category == "billing":
        entry = {
            "question": "how can i check my payment status",
            "answer": "You can check your payment status in the billing section.",
            "keywords": ["payment", "status", "fee"],
            "category": category
        }

    elif category == "account":
        entry = {
            "question": "how do i update my registered mobile number",
            "answer": "You can update your mobile number in account settings.",
            "keywords": ["mobile", "number", "update"],
            "category": category
        }

    else:
        entry = {
            "question": "where can i find college information",
            "answer": "You can find college information on the official website.",
            "keywords": ["college", "information", "website"],
            "category": category
        }

    fixed_entries.append(entry)

df = pd.DataFrame(fixed_entries)
print(df)


# Q2. Generate and Score a Hypothesis

def search_faq(query, df):
    query_words = set(re.findall(r'\w+', query.lower()))
    results = []

    for index, row in df.iterrows():
        keywords = set(word.lower() for word in row["keywords"])
        matched = query_words.intersection(keywords)

        if matched:
            score = len(matched) / len(keywords)

            results.append({
                "Question": row["question"],
                "Answer": row["answer"],
                "Score": score
            })

    results.sort(key=lambda x: x["Score"], reverse=True)
    return results


query = input("Enter your question: ")
results = search_faq(query, df)

for result in results:
    print(result)


# Q3. Find Questions Belonging to Same Category

def same_category(category_name, df):
    return df[df["category"] == category_name]


category_name = input("Enter category name: ")
print(same_category(category_name, df))


# Q4. Add New Keyword and Save CSV File

print("Available FAQ entries:")
print(df[["question", "category"]])

index = int(input("Enter entry index: "))
new_keyword = input("Enter new keyword: ")

df.at[index, "keywords"].append(new_keyword)

df.to_csv(roll_no + "_faq_data.csv", index=False)

print("Updated DataFrame:")
print(df)
print("CSV file saved successfully.")


# Q5. Count FAQ Entries Per Category

print(df.groupby("category").size())


# Q6. Display All Entries with Highest Matching Score

def search_faq_with_ties(query, df):
    results = search_faq(query, df)

    if not results:
        print("No matching FAQ found.")
        return

    highest_score = results[0]["Score"]

    top_matches = [
        result for result in results
        if result["Score"] == highest_score
    ]

    print("Highest matching score:", highest_score)
    print("Number of matching entries:", len(top_matches))

    for result in top_matches:
        print("Question:", result["Question"])
        print("Answer:", result["Answer"])
        print("Score:", result["Score"])
        print()


print("Demonstration 1: Query producing a tie")
search_faq_with_ties("fee", df)

print("Demonstration 2: Query without a tie")
search_faq_with_ties("password", df)
