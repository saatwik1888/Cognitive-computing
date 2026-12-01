
# 1. Medicine Bottle Label Reader

!apt-get install -y tesseract-ocr
!pip install pytesseract opencv-python-headless

import cv2
import pytesseract
import re
import matplotlib.pyplot as plt
from google.colab import files

# Upload medicine bottle image
uploaded = files.upload()

image_path = list(uploaded.keys())[0]

# Read image
image = cv2.imread(image_path)

# Display original image
plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Medicine Bottle Label")
plt.axis("off")
plt.show()

# 2. Image Preprocessing

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Remove noise
gray = cv2.GaussianBlur(gray, (3, 3), 0)

# Improve image contrast using thresholding
processed = cv2.threshold(
    gray, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)[1]

plt.figure(figsize=(8, 6))
plt.imshow(processed, cmap='gray')
plt.title("Processed Image")
plt.axis("off")
plt.show()

# 3. Extract Text Using OCR

text = pytesseract.image_to_string(processed)

print("Extracted Medicine Label Text:")
print("--------------------------------")
print(text)

# 4. Extract Medicine Information

lines = [line.strip() for line in text.split('\n') if line.strip()]

# Extract dosage
dosage = re.findall(
    r'\b\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|mL|IU|%)\b',
    text,
    re.IGNORECASE
)

# Extract manufacturing date
mfg = re.findall(
    r'(?:MFG|MFD|MANUFACTURED)\s*[:\-]?\s*([A-Z0-9/\-.]+)',
    text,
    re.IGNORECASE
)

# Extract expiry date
expiry = re.findall(
    r'(?:EXP|EXPIRY|USE BY|USE BEFORE)\s*[:\-]?\s*([A-Z0-9/\-.]+)',
    text,
    re.IGNORECASE
)

# Extract batch number
batch = re.findall(
    r'(?:BATCH|B\.?NO\.?|LOT)\s*[:\-]?\s*([A-Z0-9\-]+)',
    text,
    re.IGNORECASE
)

# Identify possible medicine name
medicine_name = "Not identified"

for line in lines:
    if (
        len(line) > 2
        and not re.search(
            r'\b(mfg|mfd|exp|expiry|batch|lot|mg|mcg|ml|dosage)\b',
            line,
            re.IGNORECASE
        )
        and not re.fullmatch(r'[\d\s./-]+', line)
    ):
        medicine_name = line
        break

# 5. Display Extracted Information

print("\nMEDICINE INFORMATION")
print("----------------------------")

print("Medicine Name:", medicine_name)
print("Dosage:", dosage if dosage else "Not found")
print("Manufacturing Date:", mfg if mfg else "Not found")
print("Expiry Date:", expiry if expiry else "Not found")
print("Batch Number:", batch if batch else "Not found")

print("\nLabel Reading Completed!")

# 6. Save Extracted Information

with open("medicine_report.txt", "w") as file:
    file.write("MEDICINE LABEL REPORT\n")
    file.write("--------------------\n")
    file.write("Medicine Name: " + medicine_name + "\n")
    file.write("Dosage: " + str(dosage) + "\n")
    file.write("Manufacturing Date: " + str(mfg) + "\n")
    file.write("Expiry Date: " + str(expiry) + "\n")
    file.write("Batch Number: " + str(batch) + "\n")
    file.write("\nComplete OCR Text:\n" + text)

print("\nReport saved successfully!")
files.download("medicine_report.txt")
