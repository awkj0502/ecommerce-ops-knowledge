import dashscope
import os
from langchain_community.chat_models import ChatTongyi  # 新增：通义千问

from dotenv import load_dotenv
load_dotenv()  

dashscope_api_key = os.environ.get("DASHSCOPE_API_KEY", "not_provided")
print(f"Dashscope API Key: {dashscope_api_key}")