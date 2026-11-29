import re


def clean_text(text):
    """
    清理 PDF 提取后的文本。

    注意：
    不删除医学数值、药物名称、英文缩写、
    单位和具有医学意义的特殊符号。
    """

    if not isinstance(text, str):
        raise TypeError(
            "输入文本必须是字符串"
        )

    # 统一换行符
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # 去除每行首尾多余空格
    lines = [
        line.strip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # 合并连续空格和制表符
    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    # 合并连续空行
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    # 删除文本首尾空白
    text = text.strip()

    return text