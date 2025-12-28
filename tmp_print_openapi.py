import requests
import json

resp = requests.get('http://127.0.0.1:8000/openapi.json', timeout=10)
print('status', resp.status_code)
if resp.status_code==200:
    o = resp.json()
    for k in sorted(o.get('paths',{}).keys()):
        print(k)
else:
    print(resp.text)
