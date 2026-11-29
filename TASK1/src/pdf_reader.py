import fitz
from pathlib import Path


def extract_pdf_text(pdf_path):
    """
    从 PDF 文件中提取文本。

    Args:
        pdf_path: PDF 文件路径

    Returns:
        str: 提取后的完整文本
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF 文件不存在：{pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            "输入文件不是 PDF 格式"
        )

    all_text = []

    try:
        doc = fitz.open(str(pdf_path))

        if len(doc) == 0:
            raise ValueError("PDF 文件没有页面")

        for page_num, page in enumerate(doc, start=1):

            text = page.get_text("text")

            all_text.append(
                f"\n===== 第 {page_num} 页 =====\n"
                f"{text}"
            )

        doc.close()

    except Exception as e:
        raise RuntimeError(
            f"PDF 文本提取失败：{e}"
        ) from e

    result = "\n".join(all_text)

    if not result.strip():
        raise ValueError(
            "PDF 未提取到有效文本，"
            "可能是扫描版 PDF，需要使用 OCR。"
        )

    return result


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    pdf_path = (
        project_root
        / "A case of portal vein recanalization and symptomatic heart failure.pdf"
    )

    text = extract_pdf_text(pdf_path)

    output_path = project_root / "extracted_text.txt"

    output_path.write_text(
        text,
        encoding="utf-8"
    )

    print("PDF 文本提取完成！")
    print(f"文本保存位置：{output_path}")