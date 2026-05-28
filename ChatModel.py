import os
from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="gpt-oss:120b:cloud",
    temperature=0.7,
)