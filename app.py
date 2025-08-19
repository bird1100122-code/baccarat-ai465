
import streamlit as st
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="五花色（撲克牌花色）AI 預測 · 手機友好", layout="wide")

# ===== State =====
if "history" not in st.session_state:
    st.session_state.history = []                # e.g. ["紅心","方塊","黑桃","梅花","王"]
if "model" not in st.session_state:
    st.session_state.model = RandomForestClassifier(n_estimators=300, random_state=42)

LABELS = ["紅心","方塊","黑桃","梅花","王"]
EMOJI  = {"紅心":"♥️","方塊":"♦️","黑桃":"♠️","梅花":"♣️","王":"🃏"}
COLOR  = {"紅心":"#e74c3c","方塊":"#e67e22","黑桃":"#2c3e50","梅花":"#27ae60","王":"#8e44ad"}

# ===== Sidebar (Settings) =====
with st.sidebar:
    st.header("⚙️ 設定")
    look_back = st.slider("訓練視窗（用幾步預測下一步）", 3, 20, 6, 1)
    topn = st.slider("Top‑N 建議數量", 1, 5, 3, 1)
    show_road = st.toggle("顯示簡易大路（手機可關閉）", value=False)
    if st.button("清除紀錄 / 重置"):
        st.session_state.history = []

st.title("🎯 五花色（♥️ ♦️ ♠️ ♣️ 🃏）AI 預測")

# ===== Buttons: 四方四格（四花色呈 2×2），王置於下方置中 =====
row1 = st.columns(2)
with row1[0]:
    if st.button(f"{EMOJI['紅心']} 紅心", use_container_width=True):
        st.session_state.history.append("紅心")
with row1[1]:
    if st.button(f"{EMOJI['方塊']} 方塊", use_container_width=True):
        st.session_state.history.append("方塊")

row2 = st.columns(2)
with row2[0]:
    if st.button(f"{EMOJI['黑桃']} 黑桃", use_container_width=True):
        st.session_state.history.append("黑桃")
with row2[1]:
    if st.button(f"{EMOJI['梅花']} 梅花", use_container_width=True):
        st.session_state.history.append("梅花")

row3 = st.columns([1,1,1])
with row3[1]:
    if st.button(f"{EMOJI['王']} 王", use_container_width=True):
        st.session_state.history.append("王")
with row3[2]:
    if st.button("清除紀錄 ❌", use_container_width=True):
        st.session_state.history = []

# ===== History (compact for mobile) =====
st.markdown("#### 📜 已開紀錄（最近 60）")
if st.session_state.history:
    short = st.session_state.history[-60:]
    st.write(" ".join([EMOJI[x] for x in short]))
else:
    st.caption("尚無紀錄")

# ===== ML: train + predict (Top‑N) =====
name_to_id = {n:i for i,n in enumerate(LABELS)}
id_to_name = {i:n for n,i in name_to_id.items()}

def predict_topn(seq_labels, k, topn):
    if len(seq_labels) <= k: return None, None, None
    seq = [name_to_id[x] for x in seq_labels if x in name_to_id]
    if len(seq) <= k: return None, None, None

    X, y = [], []
    for i in range(len(seq)-k):
        X.append(seq[i:i+k])
        y.append(seq[i+k])
    model = st.session_state.model
    model.fit(np.array(X), np.array(y))

    test = np.array(seq[-k:]).reshape(1,-1)
    probs = model.predict_proba(test)[0]
    classes = model.classes_  # indices subset

    # Build full 5-class vector
    full = {id_to_name[i]:0.0 for i in range(5)}
    for i,cls in enumerate(classes):
        full[id_to_name[int(cls)]] = float(probs[i])

    # Sorted list
    sorted_items = sorted(full.items(), key=lambda x: x[1], reverse=True)
    return sorted_items[:topn], sorted_items, sorted_items[0][0]

need = max(6, look_back)
top_list, all_probs, best = (None, None, None)
if len(st.session_state.history) >= need:
    top_list, all_probs, best = predict_topn(st.session_state.history, look_back, topn)

# ===== Prediction block just under buttons =====
st.markdown("#### 🔮 預測結果")
if all_probs is None:
    st.info(f"請至少輸入 {need} 筆紀錄後顯示 AI 機率與建議。")
else:
    # 建議（顯示在最上方，貼近按鍵區）
    st.success(f"建議：**{EMOJI[best]} {best}**")

    # 機率條（緊跟建議之後）
    st.markdown("**機率**")
    for label, p in all_probs:
        st.progress(p, text=f"{EMOJI[label]} {label}  {p:.2f}")

    # Top‑N 清單
    st.markdown("**Top‑N 建議**")
    for i,(lbl,p) in enumerate(top_list, start=1):
        st.write(f"Top {i}: {EMOJI[lbl]} **{lbl}**　`{p:.2f}`")

# ===== Optional: Simple road map (toggle) =====
if show_road:
    st.markdown("#### 🔵 簡易大路（示意）")
    grid_cols, grid_rows = 14, 8
    grid = [["" for _ in range(grid_cols)] for _ in range(grid_rows)]
    x=y=0; last=None
    for h in st.session_state.history[-(grid_cols*grid_rows):]:
        if last is None or h != last:
            if last is not None:
                x += 1; y = 0
            last = h
        else:
            y += 1
            if y >= grid_rows:
                x += 1; y = 0
        if x >= grid_cols: break
        grid[y][x] = h

    cols = st.columns(grid_cols)
    for r in range(grid_rows):
        for c in range(grid_cols):
            with cols[c]:
                v = grid[r][c]
                st.markdown(EMOJI.get(v,"⬜️"))
