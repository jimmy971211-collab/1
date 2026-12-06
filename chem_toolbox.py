import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="化工計算工具箱", page_icon="⚗️")
st.title("⚗️ 化工計算工具箱")
st.caption("把課堂上的公式變成可以拖滑桿的網頁")

tab1, tab2, tab3, tab4 = st.tabs(["🌡️ 蒸氣壓與沸點", "🎈 理想氣體", "⏱️ 反應速率", "🧪 溶液稀釋"])

# ---------- 分頁 1:Antoine 方程式 ----------
# log10(P) = A - B / (C + T),P 單位 mmHg,T 單位 °C
ANTOINE = {
    "水": (8.07131, 1730.63, 233.426),
    "乙醇": (8.20417, 1642.89, 230.300),
    "苯": (6.90565, 1211.033, 220.790),
    "甲苯": (6.95464, 1344.8, 219.482),
}
with tab1:
    st.subheader("蒸氣壓曲線與沸點")
    chosen = st.multiselect("選擇物質", list(ANTOINE), default=["水", "乙醇"])
    p_target = st.slider("操作壓力 (mmHg)", 50, 1520, 760, step=10)
    st.caption("760 mmHg = 1 atm。把壓力調低,就是減壓蒸餾。")

    if chosen:
        cols = st.columns(len(chosen))
        for col, name in zip(cols, chosen):
            A, B, C = ANTOINE[name]
            bp = B / (A - np.log10(p_target)) - C
            col.metric(f"{name}沸點", f"{bp:.1f} °C")

        T = np.arange(0, 151)
        data = {name: 10 ** (ANTOINE[name][0] - ANTOINE[name][1] / (ANTOINE[name][2] + T))
                for name in chosen}
        st.line_chart(pd.DataFrame(data, index=T))
        st.caption("橫軸:溫度 (°C),縱軸:蒸氣壓 (mmHg)。Antoine 係數只在各物質的適用溫度範圍內準確。")

# ---------- 分頁 2:理想氣體 ----------
with tab2:
    st.subheader("理想氣體方程式 PV = nRT")
    R = 0.082057  # L·atm/(mol·K)
    unknown = st.radio("要求哪一個?", ["壓力 P", "體積 V", "莫耳數 n", "溫度 T"], horizontal=True)

    if unknown != "壓力 P":
        P = st.number_input("壓力 P (atm)", 0.01, 500.0, 1.0)
    if unknown != "體積 V":
        V = st.number_input("體積 V (L)", 0.001, 100000.0, 22.4)
    if unknown != "莫耳數 n":
        n = st.number_input("莫耳數 n (mol)", 0.001, 10000.0, 1.0)
    if unknown != "溫度 T":
        T_c = st.number_input("溫度 T (°C)", -200.0, 2000.0, 0.0)
        T_k = T_c + 273.15

    if unknown == "壓力 P":
        st.metric("壓力 P", f"{n * R * T_k / V:.3f} atm")
    elif unknown == "體積 V":
        st.metric("體積 V", f"{n * R * T_k / P:.3f} L")
    elif unknown == "莫耳數 n":
        st.metric("莫耳數 n", f"{P * V / (R * T_k):.3f} mol")
    else:
        st.metric("溫度 T", f"{P * V / (n * R) - 273.15:.1f} °C")
    st.caption("預設值是 0 °C、1 atm、1 mol,體積會是 22.4 L。")

# ---------- 分頁 3:阿瑞尼斯方程式 + 一階反應 ----------
with tab3:
    st.subheader("溫度如何影響反應速率")
    log_a = st.slider("頻率因子 A 的次方 (A = 10^x, 1/s)", 4.0, 14.0, 8.0, step=0.5)
    ea = st.slider("活化能 Ea (kJ/mol)", 20, 150, 70)
    temp_c = st.slider("反應溫度 (°C)", 0, 200, 50)
    t_max = st.slider("模擬時間 (分鐘)", 10, 600, 120, step=10)

    Rj = 8.314
    def rate_const(t_celsius):
        return 10 ** log_a * np.exp(-ea * 1000 / (Rj * (t_celsius + 273.15)))

    k = rate_const(temp_c)
    k_hot = rate_const(temp_c + 10)
    c1, c2, c3 = st.columns(3)
    c1.metric("速率常數 k", f"{k:.2e} 1/s")
    c2.metric("半衰期", f"{np.log(2) / k / 60:.1f} 分鐘")
    c3.metric("升溫 10 °C", f"速率 x{k_hot / k:.2f}")

    minutes = np.linspace(0, t_max, 200)
    conv = 1 - np.exp(-k * minutes * 60)
    st.line_chart(pd.DataFrame({"轉化率 X": conv}, index=minutes))
    st.caption("一階反應:X = 1 - exp(-kt)。橫軸:時間 (分鐘)。")

# ---------- 分頁 4:溶液稀釋 ----------
with tab4:
    st.subheader("溶液稀釋 C1V1 = C2V2")
    c1v = st.number_input("原液濃度 C1 (M)", 0.001, 20.0, 12.0)
    c2v = st.number_input("目標濃度 C2 (M)", 0.001, 20.0, 1.0)
    v2 = st.number_input("目標體積 V2 (mL)", 1.0, 100000.0, 500.0)

    if c2v > c1v:
        st.error("目標濃度不能比原液高,請調整數字。")
    else:
        v1 = c2v * v2 / c1v
        a, b = st.columns(2)
        a.metric("需要的原液", f"{v1:.2f} mL")
        b.metric("需要加的水", f"{v2 - v1:.2f} mL")
        st.warning("稀釋濃酸時,要把酸慢慢加進水裡,不要把水倒進酸。")