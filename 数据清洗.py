from __future__ import annotations

from typing import List, Tuple

import pandas as pd
import streamlit as st

from app_utils import (
    FilterCondition,
    apply_filters,
    dataframe_overview,
    dataframe_to_csv_bytes,
    detect_column_type,
    load_csv,
    numeric_summary,
)


MAX_FILTERS = 5


def _initialize_state(uploaded_file: "st.runtime.uploaded_file_manager.UploadedFile") -> None:
    """Load the uploaded CSV and initialise Streamlit session state."""

    file_identifier = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("current_file_id") == file_identifier:
        return

    try:
        df = load_csv(uploaded_file)
    except Exception as error:  # pragma: no cover - Streamlit runtime feedback
        st.session_state.pop("current_file_id", None)
        st.session_state.pop("original_df", None)
        st.session_state.pop("working_df", None)
        st.session_state.pop("last_filtered_df", None)
        raise error

    st.session_state["current_file_id"] = file_identifier
    st.session_state["original_df"] = df
    st.session_state["working_df"] = df.copy()
    st.session_state["last_filtered_df"] = None
    st.session_state["rename_mapping"] = {column: column for column in df.columns}


def _operator_options(column_type: str) -> List[Tuple[str, str]]:
    numeric_options: List[Tuple[str, str]] = [
        ("在区间内", "between"),
        ("不在区间内", "not_between"),
        ("大于", "gt"),
        ("大于或等于", "ge"),
        ("小于", "lt"),
        ("小于或等于", "le"),
        ("等于", "eq"),
        ("不等于", "neq"),
        ("属于集合", "isin"),
        ("不属于集合", "notin"),
        ("为空", "isna"),
        ("不为空", "notna"),
    ]

    text_options: List[Tuple[str, str]] = [
        ("等于", "eq"),
        ("不等于", "neq"),
        ("包含", "contains"),
        ("不包含", "not_contains"),
        ("属于集合", "isin"),
        ("不属于集合", "notin"),
        ("为空", "isna"),
        ("不为空", "notna"),
    ]

    if column_type == "numeric":
        return numeric_options
    if column_type == "datetime":
        # Datetime shares the same operator set as numeric in the filtering logic
        return numeric_options
    return text_options


def _parse_range_input(raw_value: str) -> Tuple[str | None, str | None]:
    raw_value = (raw_value or "").replace("；", ";").replace("，", ",")
    separators = [";", ",", "-", "～"]
    for separator in separators:
        if separator in raw_value:
            tokens = [token.strip() for token in raw_value.split(separator)]
            cleaned = [token for token in tokens if token != ""]
            if len(cleaned) == 1:
                return cleaned[0], None
            if len(cleaned) >= 2:
                return cleaned[0], cleaned[1]
    cleaned_value = raw_value.strip()
    return (cleaned_value, None) if cleaned_value else (None, None)


def _render_sidebar_summary(df: pd.DataFrame) -> None:
    st.sidebar.markdown("### 当前数据概览")
    st.sidebar.metric("行数", f"{len(df):,}")
    st.sidebar.metric("列数", f"{df.shape[1]:,}")
    missing_ratio = (df.isna().sum().sum() / (df.size or 1)) * 100
    st.sidebar.metric("缺失值占比", f"{missing_ratio:.2f}%")
    st.sidebar.caption("下载按钮会导出当前正在使用的数据。")
    st.sidebar.download_button(
        "下载清洗后的 CSV",
        data=dataframe_to_csv_bytes(df),
        file_name="cleaned_data.csv",
        mime="text/csv",
    )


def _reset_to_original() -> None:
    st.session_state["working_df"] = st.session_state["original_df"].copy()
    st.session_state["last_filtered_df"] = None
    st.session_state["rename_mapping"] = {
        column: column for column in st.session_state["original_df"].columns
    }
    st.success("已恢复为上传时的原始数据。")
    st.experimental_rerun()


def _render_filter_form(df: pd.DataFrame) -> None:
    st.subheader("筛选与清洗")
    st.caption("配置多条筛选条件后点击 **应用筛选**，可以选择将结果替换当前数据或仅做临时查看。")

    with st.form("filter_form"):
        filter_conditions: List[FilterCondition] = []

        for index in range(MAX_FILTERS):
            with st.expander(f"筛选条件 {index + 1}", expanded=index == 0):
                column = st.selectbox(
                    "选择列",
                    options=["（不使用）"] + df.columns.tolist(),
                    key=f"filter_column_{index}",
                )

                if column == "（不使用）":
                    continue

                column_type = detect_column_type(df[column])
                operator_options = _operator_options(column_type)
                operator_labels = [option[0] for option in operator_options]
                operator_codes = {label: code for label, code in operator_options}

                operator_label = st.selectbox(
                    "筛选方式",
                    options=operator_labels,
                    key=f"operator_{index}",
                )
                operator = operator_codes[operator_label]

                value: str | Tuple[str | None, str | None] | None

                if operator in {"between", "not_between"}:
                    placeholder = "最小值, 最大值" if column_type != "datetime" else "起始日期, 截止日期"
                    range_value = st.text_input(
                        "范围",
                        key=f"range_value_{index}",
                        placeholder=placeholder,
                    )
                    value = _parse_range_input(range_value)
                elif operator in {"isin", "notin"}:
                    value = st.text_input(
                        "多个取值请使用分号或逗号分隔",
                        key=f"collection_value_{index}",
                    )
                elif operator in {"isna", "notna"}:
                    value = None
                else:
                    placeholder = "输入比较值"
                    value = st.text_input(
                        placeholder,
                        key=f"single_value_{index}",
                    )

                filter_conditions.append(
                    FilterCondition(
                        column=column,
                        operator=operator,
                        value=value,
                        column_type=column_type,
                    )
                )

        apply_filter = st.form_submit_button("应用筛选")

    if apply_filter and filter_conditions:
        filtered_df = apply_filters(df, filter_conditions)
        st.session_state["last_filtered_df"] = filtered_df
        st.success(f"共筛选出 {len(filtered_df)} 行数据。")
    elif apply_filter:
        st.warning("请至少配置一条有效的筛选条件。")

    if st.session_state.get("last_filtered_df") is not None:
        filtered_df = st.session_state["last_filtered_df"]
        st.write("**筛选结果预览**")
        st.dataframe(filtered_df, use_container_width=True)

        action_columns = st.columns(3)
        if action_columns[0].button("替换当前数据为筛选结果"):
            st.session_state["working_df"] = filtered_df.copy()
            st.session_state["last_filtered_df"] = None
            st.success("当前数据已更新为筛选结果。")
            st.experimental_rerun()

        if action_columns[1].button("从当前数据中删除这些行"):
            updated_df = df.drop(filtered_df.index).reset_index(drop=True)
            st.session_state["working_df"] = updated_df
            st.session_state["last_filtered_df"] = None
            st.success("已从当前数据中删除筛选出的行。")
            st.experimental_rerun()

        action_columns[2].download_button(
            "下载筛选结果 CSV",
            data=dataframe_to_csv_bytes(filtered_df),
            file_name="filtered_data.csv",
            mime="text/csv",
        )


def _render_preview_tab(df: pd.DataFrame) -> None:
    st.subheader("当前数据预览")
    st.caption("默认显示前 100 行，可通过复选框切换查看全部数据。")

    show_full = st.checkbox("显示全部数据", value=False)
    preview_df = df if show_full else df.head(100)
    st.dataframe(preview_df, use_container_width=True)

    diff_expander = st.expander("与原始数据对比")
    with diff_expander:
        original_df = st.session_state["original_df"]
        st.write("原始数据 (前 50 行)")
        st.dataframe(original_df.head(50), use_container_width=True)


def _render_profile_tab(df: pd.DataFrame) -> None:
    st.subheader("字段统计与概览")
    st.caption("帮助识别缺失值、异常值以及字段的取值分布。")

    overview_df = dataframe_overview(df)
    st.write("字段概览")
    st.dataframe(overview_df, use_container_width=True)

    st.write("数值列统计")
    numeric_df = numeric_summary(df)
    if numeric_df.empty:
        st.info("当前数据没有可供统计的数值列。")
    else:
        st.dataframe(numeric_df, use_container_width=True)


def _render_column_management_tab(df: pd.DataFrame) -> None:
    st.subheader("列管理")
    st.caption("可批量重命名列或删除不需要的字段。")

    rename_state = st.session_state.get("rename_mapping", {})
    aligned_state = {column: rename_state.get(column, column) for column in df.columns}
    st.session_state["rename_mapping"] = aligned_state

    rename_df = pd.DataFrame(
        {
            "当前列名": list(aligned_state.keys()),
            "新的列名": list(aligned_state.values()),
        }
    )

    edited_df = st.data_editor(
        rename_df,
        hide_index=True,
        use_container_width=True,
        key="rename_editor",
        column_config={
            "当前列名": st.column_config.TextColumn("当前列名", disabled=True),
            "新的列名": st.column_config.TextColumn(
                "新的列名",
                help="修改后点击下方按钮应用，列名需保持唯一。",
            ),
        },
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("应用列重命名", type="primary"):
            new_names = edited_df["新的列名"].tolist()
            if len(set(new_names)) != len(new_names):
                st.error("列名存在重复，请修改后再尝试。")
            else:
                mapping = {
                    current: new
                    for current, new in zip(edited_df["当前列名"], new_names)
                    if new and new != current
                }
                if mapping:
                    updated_df = df.rename(columns=mapping)
                    st.session_state["working_df"] = updated_df
                    st.session_state["rename_mapping"] = {
                        current: new for current, new in zip(edited_df["当前列名"], new_names)
                    }
                    st.success("列名已更新。")
                    st.experimental_rerun()
                else:
                    st.info("未检测到需要更新的列名。")

    with col2:
        drop_columns = st.multiselect("选择要删除的列", options=df.columns.tolist(), key="drop_columns")
        if st.button("删除所选列"):
            if not drop_columns:
                st.info("尚未选择需要删除的列。")
            else:
                updated_df = df.drop(columns=drop_columns)
                st.session_state["working_df"] = updated_df
                st.session_state["rename_mapping"] = {
                    column: name for column, name in st.session_state["rename_mapping"].items() if column not in drop_columns
                }
                st.success("已删除所选列。")
                st.experimental_rerun()


def main() -> None:
    st.set_page_config(page_title="CSV 数据清洗", layout="wide")
    st.title("CSV 数据清洗与探索")
    st.write("上传问卷或调研 CSV，完成列重命名、筛选和初步质量检查。")

    uploaded_file = st.sidebar.file_uploader("上传 CSV 文件", type=["csv"])

    if uploaded_file is None:
        st.info(
            "请在左侧上传 CSV 文件以开始数据清洗。建议文件编码为 UTF-8，如遇乱码可尝试在本地另存为 UTF-8 格式后再上传。"
        )
        return

    try:
        _initialize_state(uploaded_file)
    except Exception as error:  # pragma: no cover - Streamlit runtime feedback
        st.error(f"读取 CSV 文件失败：{error}")
        return

    working_df: pd.DataFrame = st.session_state["working_df"]
    _render_sidebar_summary(working_df)

    if st.sidebar.button("恢复原始数据", type="primary"):
        _reset_to_original()

    tabs = st.tabs(["数据预览", "列管理", "筛选与清洗", "字段统计"])

    with tabs[0]:
        _render_preview_tab(working_df)

    with tabs[1]:
        _render_column_management_tab(working_df)

    with tabs[2]:
        _render_filter_form(working_df)

    with tabs[3]:
        _render_profile_tab(working_df)

    st.markdown("---")
    st.caption(
        "在下载按钮导出的文件中会保留已应用的所有重命名和筛选结果。若要重新开始，可点击侧边栏的“恢复原始数据”。"
    )


if __name__ == "__main__":
    main()

