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
try:
    res = requests.post("http://localhost:5055/api/predict", json=payload)
    print("STATUS", res.status_code)
    data = res.json()
    if 'classification' in data:
        print("CLASSIFICATION:", data['classification'])
    if 'recommendations' in data:
        print("RECOMMENDATIONS STATUS: FOUND")
        print("RECOMMENDATIONS SEVERITY:", data['recommendations'].get('severity'))
    else:
        print("NO RECOMMENDATIONS IN DATA:", data.keys())
except Exception as e:
    print("ERROR", e)
