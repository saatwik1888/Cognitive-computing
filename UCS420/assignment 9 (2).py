
# Q1. Emotion-Aware Cognitive Assistant

!pip install deepface tf-keras opencv-python-headless matplotlib

import cv2
import matplotlib.pyplot as plt
from deepface import DeepFace
from google.colab import files

# Upload an image
uploaded = files.upload()

image_path = list(uploaded.keys())[0]

# Read image
image = cv2.imread(image_path)

# Convert image from BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display original image
plt.figure(figsize=(8, 6))
plt.imshow(rgb_image)
plt.title("Uploaded Image")
plt.axis("off")
plt.show()


# Q2. Face Detection and Emotion Analysis

result = DeepFace.analyze(
    img_path=image_path,
    actions=['emotion'],
    detector_backend='opencv',
    enforce_detection=True
)

# Handle multiple faces
if isinstance(result, dict):
    result = [result]

for i, face in enumerate(result):

    emotions = face['emotion']
    dominant_emotion = face['dominant_emotion']
    confidence = emotions[dominant_emotion]

    print("\nFace:", i + 1)
    print("Dominant Expression:", dominant_emotion)
    print("Confidence:", round(confidence, 2), "%")

    print("\nAll Expression Scores:")

    for emotion, score in emotions.items():
        print(emotion, ":", round(score, 2), "%")


# Q3. Display Detected Faces

for face in result:

    x, y, w, h = face['facial_area']['x'], face['facial_area']['y'], face['facial_area']['w'], face['facial_area']['h']

    emotion = face['dominant_emotion']

    cv2.rectangle(
        rgb_image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        rgb_image,
        emotion,
        (x, max(y - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

plt.figure(figsize=(8, 6))
plt.imshow(rgb_image)
plt.title("Facial Expression Detection")
plt.axis("off")
plt.show()


# Q4. Cognitive Assistant Response

responses = {
    'happy': "You appear to be smiling! Keep enjoying your day.",
    'sad': "Your facial expression appears sad. Would you like to take a break?",
    'angry': "You appear to have an angry expression. Consider taking a moment to relax.",
    'fear': "Your expression appears fearful. Take a moment to feel comfortable.",
    'surprise': "You appear surprised! Something unexpected?",
    'disgust': "Your expression appears to show disgust.",
    'neutral': "Your facial expression appears neutral. How can I assist you?"
}

for face in result:

    emotion = face['dominant_emotion']

    print("\nCOGNITIVE ASSISTANT")
    print("---------------------------")
    print("Detected Expression:", emotion.capitalize())
    print("Assistant:", responses.get(
        emotion,
        "I'm here if you need any assistance."
    ))


# Q5. Display Emotion Analysis Graph

emotions = result[0]['emotion']

plt.figure(figsize=(9, 5))

plt.bar(
    emotions.keys(),
    emotions.values()
)

plt.xlabel("Facial Expressions")
plt.ylabel("Confidence Score (%)")
plt.title("Emotion Detection Analysis")
plt.xticks(rotation=45)
plt.show()

print("\nEmotion Analysis Completed Successfully!")
