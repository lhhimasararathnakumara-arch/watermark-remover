import urllib.request
import urllib.parse
import json
import base64
import numpy as np
import cv2
import os

# Create dummy image
img = np.ones((100, 100, 3), dtype=np.uint8) * 255
cv2.putText(img, 'WATERMARK', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
cv2.imwrite('test_img.jpg', img)

# Create a mask with red line
mask = np.zeros((100, 100, 4), dtype=np.uint8)
cv2.line(mask, (10, 50), (90, 50), (46, 46, 229, 255), 10)
_, encoded_mask = cv2.imencode('.png', mask)
b64_mask = 'data:image/png;base64,' + base64.b64encode(encoded_mask).decode('utf-8')

# Upload image first
boundary = '----WebKitFormBoundary7MA4YWxkTrZu0gW'
body = (
    '--' + boundary + '\r\n'
    'Content-Disposition: form-data; name="file"; filename="test_img.jpg"\r\n'
    'Content-Type: image/jpeg\r\n\r\n'
).encode('utf-8')
with open('test_img.jpg', 'rb') as f:
    body += f.read()
body += ('\r\n--' + boundary + '--\r\n').encode('utf-8')

req = urllib.request.Request('http://127.0.0.1:5000/api/upload', data=body)
req.add_header('Content-Type', f'multipart/form-data; boundary={boundary}')
try:
    with urllib.request.urlopen(req) as response:
        res_data = json.loads(response.read())
        filename = res_data['filename']
except Exception as e:
    print('Upload failed:', e)
    exit()

# Process
payload = json.dumps({
    'filename': filename,
    'mask': b64_mask,
    'inpaint_radius': 3,
    'method': 'TELEA'
}).encode('utf-8')
req2 = urllib.request.Request('http://127.0.0.1:5000/api/process', data=payload)
req2.add_header('Content-Type', 'application/json')
try:
    with urllib.request.urlopen(req2) as response:
        res2_data = json.loads(response.read())
        print('Process success:', res2_data)
        output_url = res2_data['output_url']
except Exception as e:
    print('Process failed:', e)
    exit()

output_path = os.path.join('uploads', output_url.split('/')[-1])
result_img = cv2.imread(output_path)
diff = cv2.absdiff(img, result_img)
if np.sum(diff) == 0:
    print('IMAGE UNCHANGED - WATERMARK STILL THERE')
else:
    print('IMAGE CHANGED - WATERMARK REMOVED')
