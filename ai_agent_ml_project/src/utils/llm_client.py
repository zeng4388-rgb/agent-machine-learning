"""
LLM 客户端模块 - 支持多种大模型接入
"""
import os
import json
from typing import Dict, List, Any, Optional


class LLMClient:
    """大语言模型客户端基类"""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.model = self.config.get("model", "gpt-4o")
        self.temperature = self.config.get("temperature", 0.3)
        self.max_tokens = self.config.get("max_tokens", 4096)

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """对话接口"""
        raise NotImplementedError

    def generate(self, prompt: str, system_prompt: str = None) -> str:
        """生成文本"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages)


class OpenAIClient(LLMClient):
    """OpenAI API 客户端"""

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        self.api_key = self.config.get("api_key") or os.getenv("OPENAI_API_KEY")
        self.base_url = self.config.get("base_url")

        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens)
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"[LLM Error] {str(e)}"


class LocalLLMClient(LLMClient):
    """本地模型客户端 (支持 Ollama, vLLM 等)"""

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        self.base_url = self.config.get("base_url", "http://localhost:11434")
        self.model = self.config.get("model", "llama3")

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        import requests

        try:
            # Ollama API 格式
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": kwargs.get("temperature", self.temperature)
                    }
                },
                timeout=120
            )
            response.raise_for_status()
            return response.json()["message"]["content"]
        except Exception as e:
            return f"[Local LLM Error] {str(e)}"


def create_llm_client(config: Dict[str, Any] = None) -> LLMClient:
    """工厂函数：创建LLM客户端"""
    config = config or {}
    provider = config.get("provider", "openai")

    if provider == "openai":
        return OpenAIClient(config)
    elif provider == "local":
        return LocalLLMClient(config)
    else:
        raise ValueError(f"不支持的LLM提供商: {provider}")
