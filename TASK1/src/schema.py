from typing import Optional, List

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """
    基础数据模型。

    extra='forbid':
    禁止模型输出未定义字段。

    不启用 strict=True，
    允许 Pydantic 进行常规类型转换。
    """

    model_config = ConfigDict(
        extra="forbid"
    )


class PatientInfo(StrictModel):

    性别: Optional[str] = None

    年龄: Optional[int] = None

    就诊机构: Optional[str] = None


class Symptoms(StrictModel):

    症状列表: List[str]

    症状发生时间: Optional[str] = None

    症状描述: Optional[str] = None


class MedicalHistory(StrictModel):

    既往疾病史: List[str]

    既往用药史: List[str]

    手术史: Optional[str] = None

    过敏史: Optional[str] = None

    个人史: Optional[str] = None


class Diagnosis(StrictModel):

    主要诊断: List[str]

    合并疾病: List[str]

    辅助检查结果: List[str]

    实验室检查结果: List[str]

    并发症: List[str]


class Treatment(StrictModel):

    药物治疗: List[str]

    手术及介入治疗: List[str]

    对症支持治疗: List[str]

    治疗效果: Optional[str] = None


class MedicalCase(StrictModel):
    """
    完整医学病例 JSON 结构。
    """

    患者基本信息: PatientInfo

    主要症状: Symptoms

    既往史: MedicalHistory

    诊断结果: Diagnosis

    治疗方案: Treatment