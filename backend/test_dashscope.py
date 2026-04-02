import dashscope
import os

from dotenv import load_dotenv
load_dotenv()  

# 直接从环境变量读取，确认密钥
api_key = os.environ["DASHSCOPE_API_KEY"]
print(f"API Key 是否存在: {bool(api_key)}")
dashscope.api_key = api_key

# 尝试一个简单的非流式调用
from http import HTTPStatus
from dashscope import Generation

response = Generation.call(
    model='qwen-max', # 或你项目中实际使用的模型，如 qwen-plus
    prompt='你好，请回复一个“测试成功”。',
    stream=False
)
if response.status_code == HTTPStatus.OK:
    print('✅ 测试成功:', response.output.text)
else:
    print('❌ 测试失败，状态码:', response.status_code)
    print('错误信息:', response)