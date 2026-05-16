import requests
import json

# 请求的 URL
url = "http://192.168.2.126:8081/sendPush"

# 请求的 JSON 数据
payload = {
    "userId": "277081977363560000",
    "title": "摔倒",
    "content": "检测到老人最近情绪低落，可以适当给予一些安慰"
}

try:
    # 发送 POST 请求
    response = requests.post(url, json=payload)

    # 检查响应状态码
    if response.status_code == 200:
        print("请求成功!")
        print("响应内容:", response.json())
    else:
        print("请求失败:", response.status_code)
        print("响应内容:", response.text)
except requests.exceptions.RequestException as e:
    # 捕获请求异常
    print("发送请求发生错误:", str(e))
