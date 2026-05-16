import json
import os
import aiohttp
import asyncio


class ModelEndpoint:
    def __init__(
        self,
        name,
        endpoint,
        api_key,
        model_id,
        headers,
        temperature=0.7,
        max_tokens=4096,
        timeout=5,
    ):
        self.name = name
        self.endpoint = endpoint
        self.api_key = api_key
        self.model_id = model_id
        self.headers = headers
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def get_headers(self, api_key):
        # Use passed api_key, if not provided, use the default one
        use_api_key = api_key if api_key else self.api_key
        return {
            k: (
                v.replace("{api_key}", use_api_key)
                if isinstance(v, str) and "{api_key}" in v
                else v
            )
            for k, v in self.headers.items()
        }


class MultiModelClient:
    def __init__(self):
        self.models = {}

        # Doubao model configuration
        self.models["doubao"] = ModelEndpoint(
            name="doubao",
            endpoint="https://ark.cn-beijing.volces.com/api/v3/chat/completions",
            api_key=os.getenv("DOUBAO_API_KEY", ""),  # Set DOUBAO_API_KEY env var
            model_id="ep-20250302152233-k6wl8",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer {api_key}",
            },
            temperature=1.3,
            max_tokens=8192,
            timeout=5,
        )

        # GPT model configuration (Azure OpenAI)
        self.models["gpt"] = ModelEndpoint(
            name="GPT",
            endpoint="https://admin-mb0fue71-eastus2.cognitiveservices.azure.com/openai/deployments/gpt-4.1-nano/chat/completions?api-version=2025-01-01-preview",
            api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),  # Set AZURE_OPENAI_API_KEY env var
            model_id="gpt-4.1-nano",
            headers={"Content-Type": "application/json", "api-key": "{api_key}"},
            temperature=0.7,
            max_tokens=20480,
            timeout=5,
        )
        self.models["gpt-4.1-mini"] = ModelEndpoint(
            name="GPT",
            endpoint="https://admin-mb0fue71-eastus2.cognitiveservices.azure.com/openai/deployments/gpt-4.1-mini/chat/completions?api-version=2025-01-01-preview",
            api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),  # Set AZURE_OPENAI_API_KEY env var
            model_id="gpt-4.1-mini",
            headers={"Content-Type": "application/json", "api-key": "{api_key}"},
            temperature=0.7,
            max_tokens=20480,
            timeout=5,
        )
        self.models["gpt-4.1"] = ModelEndpoint(
            name="GPT",
            endpoint="https://admin-mb0fue71-eastus2.cognitiveservices.azure.com/openai/deployments/gpt-4.1/chat/completions?api-version=2025-01-01-preview",
            api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),  # Set AZURE_OPENAI_API_KEY env var
            model_id="gpt-4.1",
            headers={"Content-Type": "application/json", "api-key": "{api_key}"},
            temperature=0.7,
            max_tokens=20480,
            timeout=50,
        )

    async def chat(
        self,
        model_name,
        api_key=None,
        message=None,
        temperature=None,
        max_tokens=None,
        timeout=None,
    ):
        """
        普通非流式调用，返回完整文本
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} is not configured.")
        model = self.models[model_name]

        if message is None:
            raise ValueError("message cannot be empty")

        _temperature = temperature if temperature is not None else model.temperature
        _max_tokens = max_tokens if max_tokens is not None else model.max_tokens
        _timeout = timeout if timeout is not None else model.timeout

        headers = model.get_headers(api_key)
        payload = {
            "model": model.model_id,
            "messages": message,
            "temperature": _temperature,
            "max_tokens": _max_tokens,
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                model.endpoint, headers=headers, json=payload, timeout=_timeout
            ) as resp:
                resp.raise_for_status()
                data = await resp.json()

        if model_name: 
            return data["choices"][0]["message"]["content"]
        else:
            return data

    async def chat_stream(
        self,
        model_name,
        api_key=None,
        message=None,
        temperature=None,
        max_tokens=None,
        timeout=5,
    ):
        """
        流式返回，异步生成token片段，调用时使用：
        async for chunk in chat_stream(...): ...
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} is not configured.")
        model = self.models[model_name]

        if message is None:
            raise ValueError("message cannot be empty")

        _temperature = temperature if temperature is not None else model.temperature
        _max_tokens = max_tokens if max_tokens is not None else model.max_tokens
        _timeout = timeout if timeout is not None else model.timeout

        headers = model.get_headers(api_key)
        payload = {
            "model": model.model_id,
            "messages": message,
            "temperature": _temperature,
            "max_tokens": _max_tokens,
            "stream": True,
        }
        print(payload)

        async with aiohttp.ClientSession() as session:
            async with session.post(
                model.endpoint, headers=headers, json=payload, timeout=_timeout
            ) as resp:
                resp.raise_for_status()
                async for line_bytes in resp.content:
                    line = line_bytes.decode("utf-8").strip()
                    if not line:
                        continue
                    # SSE标准结束标记
                    if line == "data: [DONE]" or line == "[DONE]":
                        break
                    # 有些行会以 "data: " 开头
                    if line.startswith("data: "):
                        line = line[len("data: ") :]
                    try:
                        data = json.loads(line)
                        # 适配OpenAI兼容的流数据结构
                        choices = data.get("choices")
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {})
                        content = delta.get("content")
                        if content:
                            yield content
                    except Exception:
                        # 任意解析错误忽略
                        pass


async def main():
    client = MultiModelClient()

    print("=== 豆包流式回复 ===")
    async for chunk in client.chat_stream("doubao", message="给我讲一个1000字的故事"):
        print(chunk, end="", flush=True)
    print("\n--- 豆包回复完毕 ---\n")

    print("=== GPT流式回复 ===")
    gpt_api_key = os.getenv("AZURE_OPENAI_API_KEY", "")
    async for chunk in client.chat_stream(
        "gpt", api_key=gpt_api_key, message="给我讲一个1000字的故事"
    ):
        print(chunk, end="", flush=True)
    print("\n--- GPT回复完毕 ---")


if __name__ == "__main__":
    asyncio.run(main())
