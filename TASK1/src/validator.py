import json

from pathlib import Path
from pydantic import ValidationError

from schema import MedicalCase


def validate_json(data):
    """
    使用 Pydantic 校验模型返回的数据。

    Args:
        data: 模型返回的 Python 字典

    Returns:
        dict: 校验后的标准 JSON 数据
    """

    try:

        # Pydantic 数据结构校验
        validated_data = MedicalCase.model_validate(
            data
        )

        # 转换为普通 Python 字典
        result = validated_data.model_dump(
            mode="json"
        )

        return result

    except ValidationError as e:

        print("JSON 数据结构校验失败：")

        print(
            e.json(
                indent=2,
                ensure_ascii=False
            )
        )

        raise ValueError(
            "医学实体抽取结果未通过 Pydantic 校验。"
        ) from e


def save_json(data, output_path):
    """
    将校验后的数据保存为 JSON 文件。

    Args:
        data: 待保存的字典数据
        output_path: JSON 输出路径

    Returns:
        Path: 实际保存路径
    """

    output_path = Path(output_path)

    # 自动创建输出目录
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                data,
                f,
                ensure_ascii=False,
                indent=4,
                allow_nan=False
            )

        print("\nJSON 文件保存成功！")

        print(
            f"保存路径：{output_path.resolve()}"
        )

        return output_path

    except (OSError, TypeError, ValueError) as e:

        raise RuntimeError(
            f"JSON 文件保存失败：{e}"
        ) from e