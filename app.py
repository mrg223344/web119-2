import joblib
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

# =====================================================
# Page config
# =====================================================
st.set_page_config(
    page_title="FCNN-ACLF-HE Risk Calculator",
    page_icon="🧠",
    layout="centered"
)

# =====================================================
# Global CSS (UI 优化)
# =====================================================
st.markdown("""
<style>
body { background-color: #f4f6f9; }
.main-title {
    font-size: 30px; font-weight: 700; color: #0b5394; text-align: center;
}
.sub-title {
    font-size: 16px; color: #555555; text-align: center; margin-bottom: 25px;
}
.card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}
.result-high { color: #b30000; font-size: 22px; font-weight: 700; }
.result-low  { color: #1a7f37; font-size: 22px; font-weight: 700; }
.footer-note { font-size: 13px; color: #666666; }
</style>
""", unsafe_allow_html=True)

# =====================================================
# i18n 文案
# =====================================================
TEXT = {
    "zh": {
        "title": "基于 FCNN 预测乙肝相关 ACLF 发生肝性脑病风险的网页计算器",
        "subtitle": "Fully Connected Neural Network（FCNN）模型 | 科研 / 教学用途",
        "input_title": "患者入院信息",
        "ascites": "腹水（腹腔积液）",
        "gibleed": "消化道出血",
        "hypona": "低钠血症",
        "hgb": "血红蛋白（g/L）",
        "ferritin": "铁蛋白（ng/mL 或 µg/L）",
        "predict": "计算风险",
        "prob": "预测发生肝性脑病（HE）的概率",
        "high": "高风险",
        "low": "低风险",
        "threshold": "判定阈值",
        "note": [
            "本工具基于全连接神经网络（FCNN）构建，仅用于科研与教学。",
            "结果不能替代临床医生判断。",
            "请确保输入指标单位与训练数据一致。"
        ]
    },
    "en": {
        "title": "A Web-based FCNN Calculator for Predicting HE in HBV-related ACLF",
        "subtitle": "Fully Connected Neural Network (FCNN) | Research & Education Use",
        "input_title": "Admission Features",
        "ascites": "Ascites",
        "gibleed": "Gastrointestinal bleeding",
        "hypona": "Hyponatremia",
        "hgb": "Hemoglobin (g/L)",
        "ferritin": "Ferritin (ng/mL or µg/L)",
        "predict": "Calculate Risk",
        "prob": "Predicted probability of HE",
        "high": "High risk",
        "low": "Low risk",
        "threshold": "Decision threshold",
        "note": [
            "This tool is based on a Fully Connected Neural Network (FCNN).",
            "For research and educational use only.",
            "Not a substitute for clinical decision-making."
        ]
    }
}

# =====================================================
# Sidebar
# =====================================================
with st.sidebar:
    lang = st.selectbox("Language / 语言", ["zh", "en"])
    t = TEXT[lang]
    st.markdown("### 🔧 Model")
    model_dir = st.text_input("Model directory", value="ann_aclf_he_torch")

# =====================================================
# ✅ ANN 模型定义（⚠️ 必须与训练时 100% 一致）
# =====================================================
class ANNModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(16, 8),
            nn.ReLU(),

            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# =====================================================
# Load model & preprocessors
# =====================================================
scaler = joblib.load(f"{model_dir}/scaler.pkl")
feature_cols = joblib.load(f"{model_dir}/feature_cols.pkl")

model = ANNModel(len(feature_cols))
model.load_state_dict(
    torch.load(f"{model_dir}/ann_model.pt", map_location="cpu")
)
model.eval()   # ⭐ 关键：关闭 Dropout（推理模式）

# =====================================================
# Header
# =====================================================
st.markdown(f"<div class='main-title'>{t['title']}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='sub-title'>{t['subtitle']}</div>", unsafe_allow_html=True)

# =====================================================
# Input Card
# =====================================================
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown(f"### {t['input_title']}")

col1, col2 = st.columns(2)
with col1:
    ascites = st.selectbox(t["ascites"], [0, 1], format_func=lambda x: "No / 否" if x == 0 else "Yes / 是")
    gibleed = st.selectbox(t["gibleed"], [0, 1], format_func=lambda x: "No / 否" if x == 0 else "Yes / 是")
    hypona  = st.selectbox(t["hypona"],  [0, 1], format_func=lambda x: "No / 否" if x == 0 else "Yes / 是")

with col2:
    hgb = st.number_input(t["hgb"], 0.0, 300.0, 110.0)
    ferritin = st.number_input(t["ferritin"], 0.0, 100000.0, 300.0)

threshold = st.slider(t["threshold"], 0.1, 0.9, 0.5)
calc = st.button(t["predict"])
st.markdown("</div>", unsafe_allow_html=True)

# =====================================================
# Prediction
# =====================================================
if calc:
    X_input = pd.DataFrame(
        [[ascites, gibleed, hypona, hgb, ferritin]],
        columns=feature_cols
    )

    X_scaled = scaler.transform(X_input)
    X_t = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.no_grad():
        prob = float(model(X_t)[0][0])

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown(f"### {t['prob']}")
    st.metric(label="", value=f"{prob:.3f}")

    if prob >= threshold:
        st.markdown(f"<div class='result-high'>⚠ {t['high']}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='result-low'>✓ {t['low']}</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# =====================================================
# Footer
# =====================================================
st.markdown("<div class='card footer-note'>", unsafe_allow_html=True)
for line in t["note"]:
    st.write("• " + line)
st.markdown("</div>", unsafe_allow_html=True)
