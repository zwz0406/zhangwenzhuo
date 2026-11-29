import os
import json

from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv


# 获取 TASK1 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 加载 TASK1/.env
load_dotenv(
    dotenv_path=PROJECT_ROOT / ".env"
)


def get_client():
    """
    初始化阿里云百炼 OpenAI 兼容客户端。
    """

    api_key = os.getenv("DASHSCOPE_API_KEY")

    if not api_key:
        raise ValueError(
            "未找到 DASHSCOPE_API_KEY，"
            "请检查 TASK1/.env 文件。"
        )

    client = OpenAI(
        api_key=api_key,
        base_url=(
            "https://dashscope.aliyuncs.com/"
            "compatible-mode/v1"
        ),
        timeout=120.0,
        max_retries=2
    )

    return client


def extract_medical_entities(
    case_text,
    system_prompt,
    user_prompt
):
    """
    调用 Qwen 模型进行医学实体抽取。

    Args:
        case_text: PDF 提取后的病例文本
        system_prompt: System Prompt
        user_prompt: User Prompt

    Returns:
        dict: 模型输出的 JSON 数据
    """

    if not case_text or not case_text.strip():
        raise ValueError(
            "病例文本为空，无法进行实体抽取。"
        )

    # 替换 User Prompt 中的文本占位符
    prompt = user_prompt.replace(
        "{{CASE_TEXT}}",
        case_text
    )

    client = get_client()

    # 从环境变量读取模型名称，默认 qwen-plus
    model_name = os.getenv(
        "QWEN_MODEL",
        "qwen-plus"
    )

    print(f"正在调用模型：{model_name}")

    try:

        response = client.chat.completions.create(
            model=model_name,

            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0,

            response_format={
                "type": "json_object"
            }
        )

        result = response.choices[0].message.content

        if not result:
            raise ValueError(
                "模型返回内容为空。"
            )

        # 解析 JSON
        data = json.loads(result)

        if not isinstance(data, dict):
            raise ValueError(
                "模型返回的内容不是 JSON 对象。"
            )

        return data

    except json.JSONDecodeError as e:

        raise ValueError(
            f"模型返回的 JSON 格式错误：{e}"
        ) from e

    except Exception as e:

        raise RuntimeError(
            f"Qwen API 调用失败：{e}"
        ) from e