import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 页面配置
st.set_page_config(page_title="AF Recurrence Predictor", page_icon="💓")

# 加载模型包
@st.cache_resource
def get_assets():
    return joblib.load('rf_model_7vars.pkl')

pack = get_assets()

# 侧边栏：输入区域
st.sidebar.header("患者临床指标输入")
user_inputs = {}

for col in pack['features']:
    # 如果是连续变量（在 medians 里的通常是连续的，除非是编码后的）
    if col not in pack['cat_info']:
        user_inputs[col] = st.sidebar.number_input(
            f"请输入 {col}", 
            value=float(pack['medians'][col])
        )
    else:
        # 分类变量用下拉框
        user_inputs[col] = st.sidebar.selectbox(
            f"选择 {col}", 
            options=[0, 1], 
            help="根据数据字典输入 0 或 1"
        )

# 主页面
st.title("房颤消融术后 12 个月复发预测")
st.write("请输入左侧指标以评估患者风险。当前模型基于 LASSO 筛选的最重要 7 个因子构建。")

if st.button("预测复发概率", type="primary"):
    # 转换为 DataFrame
    df_input = pd.DataFrame([user_inputs])
    
    # 预处理：Log 变换 (ln(x+1))
    for c in pack['log_cols']:
        df_input[c] = np.log1p(df_input[c])
    
    # 确保特征顺序与训练时完全一致
    df_input = df_input[pack['features']]
    
    # 预测
    prob = pack['model'].predict_proba(df_input)[0][1]
    
    # 结果展示
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("复发风险概率", f"{prob:.1%}")
    with col2:
        if prob < 0.3:
            st.success("低风险：建议常规随访")
        elif prob < 0.6:
            st.warning("中风险：建议密切监测")
        else:
            st.error("高风险：建议加强药物干预或缩短随访周期")

    # 简易风险进度条
    st.progress(prob)