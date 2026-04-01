import requests
import base64
import cv2
import numpy as np

img = np.zeros((256, 256), dtype=np.uint8)
_, buffer = cv2.imencode('.png', img)
b64 = base64.b64encode(buffer).decode("utf-8")

payload = {
    "image": f"data:image/png;base64,{b64}"
}
res = requests.post("http://localhost:5055/api/predict", json=payload)
print(res.json())
