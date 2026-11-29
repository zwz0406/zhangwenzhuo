import sys

from pathlib import Path

from pdf_reader import extract_pdf_text
from text_cleaner import clean_text

from llm_extractor import extract_medical_entities

from validator import validate_json, save_json


# 获取 TASK1 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_prompt(prompt_path):
    """
    读取 Prompt 文件。
    """

    prompt_path = Path(prompt_path)

    if not prompt_path.exists():
        raise FileNotFoundError(
            f"Prompt 文件不存在：{prompt_path}"
        )

    return prompt_path.read_text(
        encoding="utf-8"
    )


def main():

    print("=" * 60)

    print("医学病例实体抽取任务 TASK1")

    print("=" * 60)

    # --------------------------------------------------
    # 1. 设置文件路径
    # --------------------------------------------------

    pdf_path = (
        PROJECT_ROOT
        / "A case of portal vein recanalization and symptomatic heart failure.pdf"
    )

    system_prompt_path = (
        PROJECT_ROOT
        / "prompts"
        / "system_prompt.txt"
    )

    user_prompt_path = (
        PROJECT_ROOT
        / "prompts"
        / "user_prompt.txt"
    )

    extracted_text_path = (
        PROJECT_ROOT
        / "extracted_text.txt"
    )

    output_json_path = (
        PROJECT_ROOT
        / "medical_case_extraction.json"
    )

    print("\n[1/6] 检查输入文件...")

    print(f"PDF 路径：{pdf_path}")

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"未找到病例 PDF 文件：{pdf_path}"
        )

    # --------------------------------------------------
    # 2. PDF 文本提取
    # --------------------------------------------------

    print("\n[2/6] 正在提取 PDF 文本...")

    case_text = extract_pdf_text(
        pdf_path
    )

    print("PDF 文本提取完成！")

    # --------------------------------------------------
    # 3. 文本预处理
    # --------------------------------------------------

    print("\n[3/6] 正在进行文本预处理...")

    case_text = clean_text(
        case_text
    )

    print(
        f"文本字符数量：{len(case_text)}"
    )

    # 保存提取后的原始文本
    extracted_text_path.write_text(
        case_text,
        encoding="utf-8"
    )

    print(
        f"提取文本保存位置：{extracted_text_path}"
    )

    # --------------------------------------------------
    # 4. 读取 Prompt
    # --------------------------------------------------

    print("\n[4/6] 正在读取 Prompt...")

    system_prompt = read_prompt(
        system_prompt_path
    )

    user_prompt = read_prompt(
        user_prompt_path
    )

    print("System Prompt 加载成功！")

    print("User Prompt 加载成功！")

    # --------------------------------------------------
    # 5. 调用 Qwen API
    # --------------------------------------------------

    print("\n[5/6] 正在调用 Qwen API...")

    result = extract_medical_entities(
        case_text=case_text,
        system_prompt=system_prompt,
        user_prompt=user_prompt
    )

    print("医学实体抽取完成！")

    # --------------------------------------------------
    # 6. JSON 校验与保存
    # --------------------------------------------------

    print("\n[6/6] 正在进行 JSON 结构校验...")

    validated_result = validate_json(
        result
    )

    print("JSON 结构校验通过！")

    save_json(
        validated_result,
        output_json_path
    )

    print("\n" + "=" * 60)

    print("TASK1 医学实体抽取任务执行成功！")

    print(
        f"最终 JSON 文件：{output_json_path.resolve()}"
    )

    print("=" * 60)


if __name__ == "__main__":

    try:

        main()

    except Exception as e:

        print("\n任务执行失败！")

        print(f"错误信息：{e}")

        sys.exit(1)