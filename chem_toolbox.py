import math
import re
from collections import Counter

import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="001", page_icon="⚗️", layout="wide")

# ====================== 共用資料與函式 ======================
# 全部 118 種元素的原子量 (g/mol),依原子序排列。
# 放射性元素沒有穩定的標準原子量,慣例是用最穩定同位素的質量數;
# 104 號以後的超重元素,各來源的數值略有不同。
ATOMIC_MASS = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011,
    "N": 14.007, "O": 15.999, "F": 18.998, "Ne": 20.180, "Na": 22.990, "Mg": 24.305,
    "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "Ar": 39.948,
    "K": 39.098, "Ca": 40.078, "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996,
    "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38,
    "Ga": 69.723, "Ge": 72.630, "As": 74.922, "Se": 78.971, "Br": 79.904, "Kr": 83.798,
    "Rb": 85.468, "Sr": 87.62, "Y": 88.906, "Zr": 91.224, "Nb": 92.906, "Mo": 95.95,
    "Tc": 98, "Ru": 101.07, "Rh": 102.91, "Pd": 106.42, "Ag": 107.87, "Cd": 112.41,
    "In": 114.82, "Sn": 118.71, "Sb": 121.76, "Te": 127.60, "I": 126.90, "Xe": 131.29,
    "Cs": 132.91, "Ba": 137.33, "La": 138.91, "Ce": 140.12, "Pr": 140.91, "Nd": 144.24,
    "Pm": 145, "Sm": 150.36, "Eu": 151.96, "Gd": 157.25, "Tb": 158.93, "Dy": 162.50,
    "Ho": 164.93, "Er": 167.26, "Tm": 168.93, "Yb": 173.05, "Lu": 174.97, "Hf": 178.49,
    "Ta": 180.95, "W": 183.84, "Re": 186.21, "Os": 190.23, "Ir": 192.22, "Pt": 195.08,
    "Au": 196.97, "Hg": 200.59, "Tl": 204.38, "Pb": 207.2, "Bi": 208.98, "Po": 209,
    "At": 210, "Rn": 222, "Fr": 223, "Ra": 226, "Ac": 227, "Th": 232.04,
    "Pa": 231.04, "U": 238.03, "Np": 237, "Pu": 244, "Am": 243, "Cm": 247,
    "Bk": 247, "Cf": 251, "Es": 252, "Fm": 257, "Md": 258, "No": 259,
    "Lr": 266, "Rf": 267, "Db": 268, "Sg": 269, "Bh": 270, "Hs": 277,
    "Mt": 278, "Ds": 281, "Rg": 282, "Cn": 285, "Nh": 286, "Fl": 289,
    "Mc": 290, "Lv": 293, "Ts": 294, "Og": 294,
}


def parse_group(s):
    """解析不含結晶水的化學式,支援 ( ) 與 [ ] 巢狀括號。回傳 {元素: 個數}。"""
    stack = [Counter()]
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in "([":
            stack.append(Counter())
            i += 1
        elif ch in ")]":
            if len(stack) == 1:
                raise ValueError("括號不成對,多了右括號")
            group = stack.pop()
            i += 1
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            mult = int(s[i:j] or 1)
            for el, c in group.items():
                stack[-1][el] += c * mult
            i = j
        elif ch.isupper():
            j = i + 1
            while j < len(s) and s[j].islower():
                j += 1
            el = s[i:j]
            k = j
            while k < len(s) and s[k].isdigit():
                k += 1
            stack[-1][el] += int(s[j:k] or 1)
            i = k
        else:
            raise ValueError(f"看不懂的字元「{ch}」。元素符號第一個字母要大寫,例如 Co 是鈷,CO 是一氧化碳")
    if len(stack) != 1:
        raise ValueError("括號不成對,少了右括號")
    return stack[0]


def parse_formula(formula):
    """支援結晶水,例如 CuSO4·5H2O。回傳 {元素: 個數}。"""
    s = formula.replace(" ", "")
    for sep in ("·", "•", "∙", ".", "*"):
        s = s.replace(sep, "*")
    total = Counter()
    for part in s.split("*"):
        m = re.match(r"^(\d+)(.*)$", part)
        mult = 1
        if m:
            mult, part = int(m.group(1)), m.group(2)
        if not part:
            raise ValueError("請輸入完整的化學式")
        for el, c in parse_group(part).items():
            total[el] += c * mult
    return total


def compute_molar_mass(formula):
    counts = parse_formula(formula)
    for el in counts:
        if el not in ATOMIC_MASS:
            raise ValueError(f"不認得的元素「{el}」,請檢查拼寫和大小寫")
    mw = sum(n * ATOMIC_MASS[el] for el, n in counts.items())
    rows = [{"元素": el, "個數": n, "原子量 (g/mol)": ATOMIC_MASS[el],
             "質量 (g/mol)": round(n * ATOMIC_MASS[el], 3),
             "質量百分比 (%)": round(n * ATOMIC_MASS[el] / mw * 100, 2)}
            for el, n in counts.items()]
    return rows, mw


KW = 1e-14


def ph_strong_acid(c):
    return -math.log10((c + math.sqrt(c * c + 4 * KW)) / 2)


def ph_strong_base(c):
    return 14 + math.log10((c + math.sqrt(c * c + 4 * KW)) / 2)


def ph_weak_acid(c, pka):
    ka = 10 ** -pka
    return -math.log10((-ka + math.sqrt(ka * ka + 4 * ka * c)) / 2)


def ph_weak_base(c, pkb):
    kb = 10 ** -pkb
    return 14 + math.log10((-kb + math.sqrt(kb * kb + 4 * kb * c)) / 2)


def buffer_ph(pka, c_acid, c_base):
    return pka + math.log10(c_base / c_acid)


def buffer_design(ph_target, pka, c_total, v_ml):
    """回傳 (鹼/酸比, [酸], [共軛鹼], 酸 mmol, 共軛鹼 mmol)"""
    r = 10 ** (ph_target - pka)
    base = c_total * r / (1 + r)
    acid = c_total / (1 + r)
    return r, acid, base, acid * v_ml, base * v_ml


def thermo_process(kind, n, t1, v1, final, cv):
    """理想氣體的可逆過程。單位:n (mol)、T (K)、V (m^3)、cv (J/mol/K)。
    等容時 final 是終點溫度 T2 (K),其他過程 final 是終點體積 V2 (m^3)。
    W 是系統對外作功(膨脹為正),ΔU = Q - W。"""
    R = 8.314
    cp = cv + R
    gamma = cp / cv
    p1 = n * R * t1 / v1
    if kind == "等容":
        v2, t2 = v1, final
    else:
        v2 = final
        if kind == "等溫":
            t2 = t1
        elif kind == "等壓":
            t2 = p1 * v2 / (n * R)
        else:  # 絕熱可逆
            t2 = t1 * (v1 / v2) ** (gamma - 1)
    p2 = n * R * t2 / v2
    du = n * cv * (t2 - t1)
    dh = n * cp * (t2 - t1)
    if kind == "等溫":
        w = n * R * t1 * math.log(v2 / v1)
        q = w
    elif kind == "等壓":
        w = p1 * (v2 - v1)
        q = dh
    elif kind == "等容":
        w = 0.0
        q = du
    else:
        w = -du
        q = 0.0
    return {"t2": t2, "v2": v2, "p1": p1, "p2": p2, "w": w, "q": q, "du": du, "dh": dh}


def thermo_curve(kind, n, t1, v1, v2, p1, p2, cv, points=100):
    """回傳 P-V 圖上的點 (V 的陣列, P 的陣列),單位 m^3 與 Pa。"""
    R = 8.314
    gamma = (cv + R) / cv
    if kind == "等容":
        return np.full(points, v1), np.linspace(p1, p2, points)
    vs = np.linspace(v1, v2, points)
    if kind == "等溫":
        ps = n * R * t1 / vs
    elif kind == "等壓":
        ps = np.full(points, p1)
    else:
        ps = p1 * (v1 / vs) ** gamma
    return vs, ps


@st.cache_data
def molar_mass_table(formula):
    """快取:同一個化學式不會重算。"""
    rows, mw = compute_molar_mass(formula)
    return pd.DataFrame(rows), mw


# ====================== 各個工具頁面 ======================
def page_molar_mass():
    st.subheader("莫耳質量計算器")
    st.caption("可以輸入任何化學式,支援括號與結晶水,例如 Ca(OH)2、Al2(SO4)3、CuSO4·5H2O。"
               "元素符號要注意大小寫,Co 是鈷,CO 是一氧化碳。")
    formula = st.text_input("化學式", "H2SO4")
    if not formula.strip():
        return
    try:
        df, mw = molar_mass_table(formula)
    except ValueError as e:
        st.error(str(e))
        return

    st.metric("莫耳質量", f"{mw:.3f} g/mol")
    st.dataframe(df, hide_index=True)

    st.subheader("配製溶液要秤多少克?")
    c = st.number_input("目標濃度 (mol/L)", 0.001, 20.0, 0.1, step=0.01, format="%g")
    v = st.number_input("目標體積 (mL)", 1.0, 100000.0, 500.0)
    st.metric("需要秤", f"{c * v / 1000 * mw:.3f} g")
    st.caption("結晶水要寫進化學式,例如 CuSO4·5H2O,秤出來的才是含水的重量。")


def page_ph():
    st.subheader("pH 與緩衝溶液")
    mode = st.radio("計算類型", ["強酸 / 強鹼", "弱酸 / 弱鹼", "緩衝溶液"], horizontal=True)

    if mode == "強酸 / 強鹼":
        kind = st.radio("種類(一元)", ["強酸", "強鹼"], horizontal=True)
        c = st.number_input("濃度 (mol/L)", 1e-8, 10.0, 0.01, step=0.001, format="%g")
        ph = ph_strong_acid(c) if kind == "強酸" else ph_strong_base(c)
        a, b = st.columns(2)
        a.metric("pH", f"{ph:.2f}")
        b.metric("pOH", f"{14 - ph:.2f}")
        st.caption("有考慮水本身的解離,所以濃度很稀時 pH 也會是合理的值。")

    elif mode == "弱酸 / 弱鹼":
        kind = st.radio("種類(一元)", ["弱酸", "弱鹼"], horizontal=True)
        c = st.number_input("濃度 (mol/L)", 1e-4, 10.0, 0.1, step=0.01, format="%g")
        if kind == "弱酸":
            pk = st.number_input("pKa", 0.0, 14.0, 4.76, step=0.01)
            ph = ph_weak_acid(c, pk)
            st.caption("預設是醋酸 (pKa = 4.76)。")
        else:
            pk = st.number_input("pKb", 0.0, 14.0, 4.75, step=0.01)
            ph = ph_weak_base(c, pk)
            st.caption("預設是氨 (pKb = 4.75)。")
        a, b = st.columns(2)
        a.metric("pH", f"{ph:.2f}")
        b.metric("pOH", f"{14 - ph:.2f}")

    else:
        presets = {"醋酸 / 醋酸根": 4.76, "碳酸 / 碳酸氫根": 6.35,
                   "磷酸二氫根 / 磷酸氫根": 7.21, "Tris-H+ / Tris": 8.07, "銨根 / 氨": 9.25}
        name = st.selectbox("緩衝對", list(presets))
        pka = st.number_input("弱酸的 pKa", 0.0, 14.0, presets[name], step=0.01, key=f"pka_{name}")
        task = st.radio("要做什麼?", ["已知濃度,求 pH", "指定 pH,配製緩衝液"], horizontal=True)

        if task == "已知濃度,求 pH":
            c_acid = st.number_input("弱酸濃度 [HA] (mol/L)", 0.001, 5.0, 0.1, step=0.01, format="%g")
            c_base = st.number_input("共軛鹼濃度 [A-] (mol/L)", 0.001, 5.0, 0.1, step=0.01, format="%g")
            st.metric("pH", f"{buffer_ph(pka, c_acid, c_base):.2f}")
        else:
            target = st.slider("目標 pH", 3.0, 11.0, 7.4, step=0.1)
            c_total = st.number_input("總濃度 [HA] + [A-] (mol/L)", 0.001, 5.0, 0.1, step=0.01, format="%g")
            vol = st.number_input("配製體積 (mL)", 1.0, 10000.0, 500.0)
            if abs(target - pka) > 1:
                st.warning("目標 pH 離 pKa 超過 1,緩衝能力很差。建議換一組 pKa 更接近的緩衝對。")
            r, acid, base, n_acid, n_base = buffer_design(target, pka, c_total, vol)
            a, b = st.columns(2)
            a.metric("需要的弱酸", f"{n_acid:.2f} mmol")
            b.metric("需要的共軛鹼", f"{n_base:.2f} mmol")
            st.write(f"[A-] / [HA] = {r:.3f}。把這兩個量的藥品溶解,加水到 {vol:.0f} mL。")
        with st.expander("公式說明"):
            st.latex(r"\mathrm{pH} = \mathrm{p}K_a + \log_{10}\frac{[\mathrm{A^-}]}{[\mathrm{HA}]}")


def page_thermo():
    st.subheader("理想氣體的熱力學過程")
    st.caption("W 是系統對外作功(膨脹為正),第一定律寫成 ΔU = Q − W。"
               "有些課本把 W 定義成外界對系統作功,符號相反,請以你的課本為準。")
    gas = st.radio("氣體種類", ["單原子 (He、Ar)", "雙原子 (N2、O2、空氣)"], horizontal=True)
    kind = st.radio("過程", ["等溫", "等壓", "等容", "絕熱"], horizontal=True)

    R = 8.314
    cv = (1.5 if gas.startswith("單") else 2.5) * R
    col1, col2, col3 = st.columns(3)
    n = col1.number_input("莫耳數 n (mol)", 0.01, 100.0, 1.0)
    t1c = col2.number_input("初始溫度 T1 (°C)", -100.0, 1000.0, 25.0)
    v1_l = col3.number_input("初始體積 V1 (L)", 1.0, 1000.0, 24.5)
    t1 = t1c + 273.15
    v1 = v1_l / 1000

    if kind == "等容":
        t2c = st.slider("終點溫度 T2 (°C)", -200, 1000, 125)
        final = t2c + 273.15
    else:
        v2_l = st.slider("終點體積 V2 (L)", 5.0, 100.0, 49.0, step=0.5)
        final = v2_l / 1000

    res = thermo_process(kind, n, t1, v1, final, cv)
    st.markdown("**終點狀態**")
    a, b, c = st.columns(3)
    a.metric("溫度 T2", f"{res['t2'] - 273.15:.1f} °C")
    b.metric("體積 V2", f"{res['v2'] * 1000:.1f} L")
    c.metric("壓力 P2", f"{res['p2'] / 1000:.1f} kPa",
             delta=f"{(res['p2'] - res['p1']) / 1000:+.1f} kPa", delta_color="off")

    st.markdown("**能量變化**")
    d, e, f, g = st.columns(4)
    d.metric("熱量 Q", f"{res['q']:,.0f} J")
    e.metric("對外作功 W", f"{res['w']:,.0f} J")
    f.metric("內能變化 ΔU", f"{res['du']:,.0f} J")
    g.metric("焓變化 ΔH", f"{res['dh']:,.0f} J")
    st.caption(f"檢查第一定律:Q − W = {res['q'] - res['w']:,.0f} J,等於 ΔU。")

    vs, ps = thermo_curve(kind, n, t1, v1, res["v2"], res["p1"], res["p2"], cv)
    df = pd.DataFrame({"體積 V (L)": vs * 1000, "壓力 P (kPa)": ps / 1000})
    st.line_chart(df, x="體積 V (L)", y="壓力 P (kPa)")
    st.caption("P-V 圖。曲線下方的面積就是氣體對外作的功。"
               "試試同樣的終點體積,比較等溫和絕熱:絕熱線比較陡,因為氣體膨脹時沒有熱量補充,溫度會下降。")


def page_gas():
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
        T_k = st.number_input("溫度 T (°C)", -200.0, 2000.0, 0.0) + 273.15

    if unknown == "壓力 P":
        st.metric("壓力 P", f"{n * R * T_k / V:.3f} atm")
    elif unknown == "體積 V":
        st.metric("體積 V", f"{n * R * T_k / P:.3f} L")
    elif unknown == "莫耳數 n":
        st.metric("莫耳數 n", f"{P * V / (R * T_k):.3f} mol")
    else:
        st.metric("溫度 T", f"{P * V / (n * R) - 273.15:.1f} °C")
    st.caption("預設值是 0 °C、1 atm、1 mol,體積會是 22.4 L。")


def page_kinetics():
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
    st.line_chart(pd.DataFrame({"轉化率 X": 1 - np.exp(-k * minutes * 60)}, index=minutes))
    st.caption("一階反應:X = 1 - exp(-kt)。橫軸:時間 (分鐘)。")


def page_dilution():
    st.subheader("溶液稀釋 C1V1 = C2V2")
    if "prep_list" not in st.session_state:
        st.session_state.prep_list = []

    name = st.text_input("溶液名稱", "HCl")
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
        if st.button("加入配製清單"):
            st.session_state.prep_list.append({
                "溶液": name, "原液濃度 (M)": c1v, "目標濃度 (M)": c2v,
                "目標體積 (mL)": v2, "取原液 (mL)": round(v1, 2), "加水 (mL)": round(v2 - v1, 2),
            })

    if st.session_state.prep_list:
        st.subheader("配製清單")
        df = pd.DataFrame(st.session_state.prep_list)
        st.dataframe(df)
        left, right = st.columns(2)
        left.download_button("下載清單 (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                             "prep_list.csv", "text/csv")
        if right.button("清空清單"):
            st.session_state.prep_list = []
            st.rerun()


# ====================== 主程式 ======================
PAGES = {
    "🧮 莫耳質量計算": page_molar_mass,
    "🧪 溶液稀釋": page_dilution,
    "🧫 pH 與緩衝溶液": page_ph,
    "🔥 熱力學過程": page_thermo,
    "🎈 理想氣體": page_gas,
    "⏱️ 反應速率": page_kinetics,
}

st.title("001")
choice = st.sidebar.radio("選擇工具", list(PAGES))
PAGES[choice]()
