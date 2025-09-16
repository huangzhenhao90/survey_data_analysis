from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

from app_utils import dataframe_to_csv_bytes


def _get_api_key() -> Optional[str]:
    return st.secrets.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")


def _create_openai_client(api_key: str):
    try:  # OpenAI Python SDK >= 1.0
        from openai import OpenAI

        return OpenAI(api_key=api_key), "client"
    except Exception:  # pragma: no cover - fallback for legacy SDK
        import openai

        openai.api_key = api_key
        return openai, "legacy"


def _parse_examples(text: str) -> List[Tuple[str, str]]:
    examples: List[Tuple[str, str]] = []
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        if "->" in candidate:
            source, label = candidate.split("->", 1)
        elif "，" in candidate:
            source, label = candidate.split("，", 1)
        elif "," in candidate:
            source, label = candidate.split(",", 1)
        else:
            continue
        examples.append((source.strip(), label.strip()))
    return examples


def _build_prompt(instruction: str, examples: Sequence[Tuple[str, str]], text: str) -> str:
    prompt_lines = [instruction.strip() or "请根据分类示例为用户反馈打标签。"]
    if examples:
        prompt_lines.append("以下是分类示例：")
        for idx, (source, label) in enumerate(examples, start=1):
            prompt_lines.append(f"示例 {idx}: 文本《{source}》 -> 分类《{label}》")
    prompt_lines.append("请仅返回分类名称，不要添加其它说明。")
    prompt_lines.append(f"待分类文本：《{text}》")
    prompt_lines.append("分类：")
    return "\n".join(prompt_lines)


def _extract_category(response_text: str) -> str:
    cleaned = response_text.strip()
    for separator in ["->", ":", "："]:
        if separator in cleaned:
            cleaned = cleaned.split(separator)[-1]
    return cleaned.strip().strip("。")


def _call_openai(
    client,
    mode: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    messages = [
        {"role": "system", "content": "You classify survey or interview responses."},
        {"role": "user", "content": prompt},
    ]

    if mode == "client":  # OpenAI SDK >= 1.0
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()

    response = client.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response["choices"][0]["message"]["content"].strip()


def _classify_texts(
    client,
    mode: str,
    instruction: str,
    examples: Sequence[Tuple[str, str]],
    lines: Sequence[str],
    model: str,
    temperature: float,
    max_tokens: int,
) -> Tuple[List[dict], List[str]]:
    results: List[dict] = []
    errors: List[str] = []

    progress = st.progress(0)
    status = st.empty()

    total = len(lines)
    for index, line in enumerate(lines, start=1):
        status.info(f"正在分析第 {index}/{total} 条文本…")
        prompt = _build_prompt(instruction, examples, line)
        try:
            response_text = _call_openai(
                client=client,
                mode=mode,
                model=model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            category = _extract_category(response_text)
            results.append(
                {
                    "序号": index,
                    "文本": line,
                    "分类": category,
                    "模型原始输出": response_text,
                }
            )
        except Exception as error:  # pragma: no cover - API errors handled at runtime
            errors.append(f"第 {index} 条文本调用失败：{error}")
            results.append(
                {
                    "序号": index,
                    "文本": line,
                    "分类": "调用失败",
                    "模型原始输出": "",
                }
            )
        progress.progress(index / total)

    progress.empty()
    status.empty()

    return results, errors


def main() -> None:
    st.set_page_config(page_title="文本分类", layout="wide")
    st.title("文本分类")
    st.write(
        "根据任务描述和示例，利用 OpenAI 模型对多条文本进行批量分类。"
        "建议为每个类别提供示例，以提升分类准确度。"
    )

    api_key = _get_api_key()
    if not api_key:
        st.warning("未检测到 OPENAI_API_KEY，请在 Streamlit secrets 或环境变量中配置后重新加载页面。")
        return

    client, mode = _create_openai_client(api_key)

    st.sidebar.header("模型设置")
    model_options = ["gpt-3.5-turbo", "gpt-4o-mini"] if mode == "client" else ["gpt-3.5-turbo", "gpt-4"]
    model = st.sidebar.selectbox("选择模型", model_options, index=0)
    temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
    max_tokens = st.sidebar.slider("每条回复的最大 Token", min_value=16, max_value=256, value=64, step=8)
    max_lines = st.sidebar.slider("单次可分析的最大行数", min_value=5, max_value=50, value=20, step=5)

    with st.form("classification_form"):
        instruction = st.text_area(
            "1. 描述分类任务（例如：请判断反馈属于功能问题、易用性问题或正向反馈）",
            height=80,
        )
        example_text = st.text_area(
            "2. 输入分类示例（每行一个，格式如：示例文本 -> 分类）",
            height=150,
        )
        raw_texts = st.text_area(
            "3. 粘贴需要分类的文本（每行一条，建议提前去除多余换行）",
            height=200,
        )
        submitted = st.form_submit_button("开始分析", type="primary")

    if not submitted:
        return

    lines = [line.strip() for line in raw_texts.splitlines() if line.strip()]
    if not lines:
        st.warning("请输入至少一条需要分类的文本。")
        return

    if len(lines) > max_lines:
        st.error(f"单次最多可分析 {max_lines} 条文本，请减少输入行数。")
        return

    examples = _parse_examples(example_text)
    if example_text and not examples:
        st.warning("未能解析出有效的示例，请确保使用 '文本 -> 分类' 的格式。")

    st.write("已解析示例：", examples if examples else "无")

    results, errors = _classify_texts(
        client=client,
        mode=mode,
        instruction=instruction,
        examples=examples,
        lines=lines,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    result_df = pd.DataFrame(results)
    st.subheader("分类结果")
    st.dataframe(result_df, use_container_width=True)

    st.download_button(
        "下载分类结果",
        data=dataframe_to_csv_bytes(result_df),
        file_name="text_classification.csv",
        mime="text/csv",
    )

    if errors:
        st.warning("\n".join(errors))


if __name__ == "__main__":
    main()

