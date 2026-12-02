


!apt-get install -y tesseract-ocr
!pip install pytesseract opencv-python-headless

import cv2
import pytesseract
import re
import matplotlib.pyplot as plt
from google.colab import files


uploaded = files.upload()

image_path = list(uploaded.keys())[0]

image = cv2.imread(image_path)

plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Medicine Bottle Label")
plt.axis("off")
plt.show()



gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


gray = cv2.GaussianBlur(gray, (3, 3), 0)


processed = cv2.threshold(
    gray, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)[1]

plt.figure(figsize=(8, 6))
plt.imshow(processed, cmap='gray')
plt.title("Processed Image")
plt.axis("off")
plt.show()



text = pytesseract.image_to_string(processed)

print("Extracted Medicine Label Text:")
print("--------------------------------")
print(text)


lines = [line.strip() for line in text.split('\n') if line.strip()]

dosage = re.findall(
    r'\b\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|mL|IU|%)\b',
    text,
    re.IGNORECASE
)


mfg = re.findall(
    r'(?:MFG|MFD|MANUFACTURED)\s*[:\-]?\s*([A-Z0-9/\-.]+)',
    text,
    re.IGNORECASE
)

expiry = re.findall(
    r'(?:EXP|EXPIRY|USE BY|USE BEFORE)\s*[:\-]?\s*([A-Z0-9/\-.]+)',
    text,
    re.IGNORECASE
)


batch = re.findall(
    r'(?:BATCH|B\.?NO\.?|LOT)\s*[:\-]?\s*([A-Z0-9\-]+)',
    text,
    re.IGNORECASE
)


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



print("\nMEDICINE INFORMATION")
print("----------------------------")

print("Medicine Name:", medicine_name)
print("Dosage:", dosage if dosage else "Not found")
print("Manufacturing Date:", mfg if mfg else "Not found")
print("Expiry Date:", expiry if expiry else "Not found")
print("Batch Number:", batch if batch else "Not found")

print("\nLabel Reading Completed!")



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
