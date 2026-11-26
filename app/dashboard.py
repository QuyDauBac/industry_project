"""Dashboard hỗ trợ quyết định cho dự đoán lỗi sản xuất bán dẫn (SECOM).

Chạy từ thư mục gốc của dự án, sau khi notebook 03 đã lưu policy:

    streamlit run app/dashboard.py

Giao diện dùng nền sáng, độ tương phản cao (khai báo trong .streamlit/config.toml
ở thư mục gốc, nên phải chạy lệnh trên từ thư mục gốc).

Đây là MÔ PHỎNG: các quan sát của tập test được phát lại theo thứ tự thời gian.
Hệ thống chỉ cảnh báo và khuyến nghị; kỹ sư là người xác nhận. Risk score chưa
hiệu chỉnh thành xác suất. Chi phí và ngưỡng đến từ giả định của nhóm (notebook 03).
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from secom_decision import (  # noqa: E402
    PRIMARY_SCENARIO, PRIMARY_SCOPE, load_policy, predict_batch,
)
from secom_utils import RESULTS_DIR, SEED, TEST_SIZE, get_split, load_secom  # noqa: E402

FEEDBACK_PATH = RESULTS_DIR / "dashboard_feedback.csv"
FEEDBACK_COLUMNS = ["logged_at", "row_index", "timestamp", "risk_score", "threshold", "engineer_decision"]


@st.cache_resource
def get_policy():
    return load_policy(PRIMARY_SCENARIO, PRIMARY_SCOPE)


@st.cache_data
def get_stream():
    """Dòng demo: quan sát test theo thứ tự thời gian, kèm risk score và khuyến nghị."""
    X, y, timestamp = load_secom()
    _, test_idx = get_split(y, test_size=TEST_SIZE, seed=SEED)
    order = timestamp.iloc[test_idx].sort_values().index
    policy = get_policy()
    stream = predict_batch(policy["model"], X.loc[order], policy["threshold"])
    stream.insert(1, "timestamp", timestamp.loc[order].to_numpy())
    stream["n_missing"] = X.loc[order].isna().sum(axis=1).to_numpy()
    stream["y_true"] = y.loc[order].to_numpy()
    return stream.reset_index(drop=True)


def read_feedback() -> pd.DataFrame:
    if FEEDBACK_PATH.is_file():
        return pd.read_csv(FEEDBACK_PATH)
    return pd.DataFrame(columns=FEEDBACK_COLUMNS)


def save_feedback(row: pd.Series, decision: str) -> None:
    """Ghi một phản hồi của kỹ sư; mỗi sản phẩm chỉ giữ phản hồi mới nhất."""
    feedback = read_feedback()
    feedback = feedback[feedback["row_index"] != int(row["row_index"])]
    new_row = {
        "logged_at": datetime.now().isoformat(timespec="seconds"),
        "row_index": int(row["row_index"]),
        "timestamp": str(row["timestamp"]),
        "risk_score": float(row["risk_score"]),
        "threshold": float(row["threshold"]),
        "engineer_decision": decision,
    }
    new_frame = pd.DataFrame([new_row], columns=FEEDBACK_COLUMNS)
    feedback = new_frame if feedback.empty else pd.concat([feedback, new_frame], ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    feedback.to_csv(FEEDBACK_PATH, index=False, encoding="utf-8-sig")


def main() -> None:
    """Điểm vào của dashboard."""
    st.set_page_config(page_title="SECOM – hỗ trợ quyết định", layout="wide")
    st.title("Dự đoán lỗi sản xuất bán dẫn (SECOM) – hỗ trợ quyết định")
    st.caption(
        "Mô phỏng: phát lại tập test theo thời gian. Hệ thống chỉ cảnh báo và khuyến nghị; "
        "kỹ sư xác nhận trước mọi hành động. Risk score không phải xác suất đã hiệu chỉnh."
    )

    try:
        policy = get_policy()
        stream = get_stream()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    threshold = policy["threshold"]
    last_position = len(stream) - 1
    if "position" not in st.session_state:
        st.session_state["position"] = 0

    with st.sidebar:
        st.header("Điều khiển mô phỏng")
        if st.button("Sản phẩm kế tiếp ▶"):
            st.session_state["position"] = min(st.session_state["position"] + 1, last_position)
        if st.button("Cảnh báo kế tiếp ⏭"):
            later_alerts = stream.index[(stream.index > st.session_state["position"]) & (stream["alert"] == 1)]
            if len(later_alerts) > 0:
                st.session_state["position"] = int(later_alerts[0])
        st.slider("Vị trí trong dòng dữ liệu", 0, last_position, key="position")
        show_truth = st.checkbox("Hiện nhãn thật (chỉ để demo)", value=False)
        st.divider()
        st.write("**Policy:**", policy["candidate_id"])
        st.write("**Kịch bản chi phí giả định:**", policy["scenario"])
        st.write("**Ngưỡng cảnh báo:**", round(threshold, 4))

    position = st.session_state["position"]
    row = stream.iloc[position]
    processed = stream.iloc[: position + 1]
    is_alert = bool(row["alert"] == 1)

    # ------------------------------------------------ Khu vực 1: Trạng thái hiện tại
    st.subheader("1. Trạng thái hiện tại")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Sản phẩm đang xét (dòng gốc)", int(row["row_index"]))
    col_b.metric("Thời điểm", str(row["timestamp"]))
    col_c.metric("Số sản phẩm đã xử lý", f"{position + 1}/{len(stream)}")
    col_d.metric("Số ô thiếu của sản phẩm", f"{int(row['n_missing'])}/590")

    # ------------------------------------------------ Khu vực 2: Risk score
    st.subheader("2. Risk score")
    col_score, col_chart = st.columns([1, 2])
    col_score.metric("Risk score Fail", f"{row['risk_score']:.3f}", delta=f"{row['risk_score'] - threshold:+.3f} so với ngưỡng", delta_color="inverse")
    col_score.write(f"Ngưỡng cảnh báo: **{threshold:.3f}**")
    recent = processed.tail(60)[["timestamp", "risk_score"]].copy()
    recent["ngưỡng"] = threshold
    # Màu đậm trên nền sáng: risk score xanh đậm, ngưỡng đỏ đậm (theme ở .streamlit/config.toml)
    col_chart.line_chart(recent.set_index("timestamp"), color=["#0B3D91", "#B00020"])

    # ------------------------------------------------ Khu vực 3: Cảnh báo
    st.subheader("3. Cảnh báo")
    if is_alert:
        st.error("CẢNH BÁO: risk score vượt ngưỡng. Sản phẩm được giữ lại chờ kỹ sư kiểm tra.")
    else:
        st.success("Không có cảnh báo cho sản phẩm này.")
    n_alerts = int(processed["alert"].sum())
    st.write(f"Số cảnh báo đến lúc này: **{n_alerts}** trên {len(processed)} sản phẩm ({n_alerts / len(processed) * 100:.1f}%).")
    recent_alerts = processed[processed["alert"] == 1].tail(5)[["row_index", "timestamp", "risk_score"]]
    if len(recent_alerts) > 0:
        st.write("Các cảnh báo gần đây:")
        st.dataframe(recent_alerts.iloc[::-1], hide_index=True)

    # ------------------------------------------------ Khu vực 4: Khuyến nghị hành động
    st.subheader("4. Khuyến nghị hành động")
    st.info(row["recommended_action"])
    if show_truth:
        st.write("Nhãn thật của sản phẩm (chỉ có trong demo, không có lúc vận hành):", "**Fail**" if row["y_true"] == 1 else "**Pass**")

    # ------------------------------------------------ Khu vực 5: Kỹ sư xác nhận
    st.subheader("5. Kỹ sư xác nhận (human-in-the-loop)")
    if is_alert:
        col_yes, col_no = st.columns(2)
        if col_yes.button("Xác nhận Fail – giữ sản phẩm để xử lý"):
            save_feedback(row, "Xác nhận Fail")
            st.success("Đã ghi: Xác nhận Fail.")
        if col_no.button("Bác bỏ cảnh báo – cho qua"):
            save_feedback(row, "Bác bỏ cảnh báo")
            st.success("Đã ghi: Bác bỏ cảnh báo.")
    else:
        st.write("Sản phẩm này không cần xác nhận.")

    feedback = read_feedback()
    if len(feedback) > 0:
        n_confirmed = int((feedback["engineer_decision"] == "Xác nhận Fail").sum())
        st.write(f"Phản hồi đã ghi: **{len(feedback)}** (xác nhận Fail: {n_confirmed}, bác bỏ: {len(feedback) - n_confirmed}).")
        st.dataframe(feedback.tail(10).iloc[::-1], hide_index=True)
        st.caption(f"Lưu tại {FEEDBACK_PATH.name}; dùng để theo dõi tỷ lệ cảnh báo đúng và làm dữ liệu huấn luyện lại (notebook 07).")


if __name__ == "__main__":
    main()
