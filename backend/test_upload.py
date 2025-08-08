import requests

url = "http://127.0.0.1:5000/predict"
file_path = r"C:\Users\satya\OneDrive\Desktop\sign\backend\asl_alphabet_test\asl_alphabet_test\D_test.jpg"  # FIXED

with open(file_path, "rb") as image_file:
    files = {"image": image_file}
    response = requests.post(url, files=files)

print(response.json())
