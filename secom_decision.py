"""Hàm hỗ trợ quyết định dùng chung cho notebook 05, 06, 07 và dashboard.

Nạp policy (mô hình + ngưỡng) do notebook 03 lưu trong
`artifacts/cost_sensitive/`, tính risk score cho quan sát thô 590 cột và
đổi thành khuyến nghị. Mọi cảnh báo đều cần kỹ sư xác nhận; module này
không tự loại sản phẩm.

Chi phí là GIẢ ĐỊNH của nhóm (đơn vị tương đối), không phải số liệu doanh nghiệp.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from secom_utils import ARTIFACT_DIR

POLICY_DIR: Path = ARTIFACT_DIR / "cost_sensitive"
PRIMARY_SCENARIO: str = "emc_r10"
PRIMARY_SCOPE: str = "cost_selected"

ACTION_ALERT = "CẢNH BÁO: giữ sản phẩm, chuyển kỹ sư kiểm tra và xác nhận"
ACTION_PASS = "Cho qua theo quy trình kiểm tra hiện có"


def load_policy(scenario: str = PRIMARY_SCENARIO, scope: str = PRIMARY_SCOPE,
                policy_dir: Path = POLICY_DIR) -> dict:
    """Nạp một policy của notebook 03.

    Đầu ra: dict gồm model (pipeline nhận 590 cột thô), threshold, candidate_id,
    family, params, scenario, scope và costs (fp, fn, tp, tn của kịch bản).
    """
    policy_dir = Path(policy_dir)
    config_path = policy_dir / "policy_configs.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Không thấy {config_path}. Hãy chạy notebook 03 trước."
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    matches = [p for p in config["policies"]
               if p["scenario"] == scenario and p["selection_scope"] == scope]
    if len(matches) != 1:
        raise ValueError(f"Cần đúng một policy cho ({scenario}, {scope}); tìm thấy {len(matches)}")
    policy = matches[0]
    model_path = policy_dir / policy["model_path"]
    if not model_path.is_file():
        raise FileNotFoundError(f"Không thấy {model_path}. Hãy chạy notebook 03 trước.")
    costs = next(s for s in config["scenarios"] if s["name"] == scenario)
    return {
        "model": joblib.load(model_path),
        "threshold": float(policy["threshold"]),
        "candidate_id": policy["selected_candidate"],
        "family": policy["selected_family"],
        "params": policy["params"],
        "scenario": scenario,
        "scope": scope,
        "costs": {"fp": costs["fp_cost"], "fn": costs["fn_cost"],
                  "tp": costs["tp_cost"], "tn": costs["tn_cost"]},
        "model_path": model_path,
    }


def fail_scores(model, X_raw: pd.DataFrame) -> np.ndarray:
    """Risk score (điểm lớp Fail) cho các quan sát thô 590 cột. Chưa hiệu chỉnh xác suất."""
    fail_column = int(np.flatnonzero(model.classes_ == 1)[0])
    return model.predict_proba(X_raw)[:, fail_column]


def recommend_action(score: float, threshold: float) -> str:
    """Khuyến nghị cho một quan sát: cảnh báo khi score >= ngưỡng."""
    return ACTION_ALERT if score >= threshold else ACTION_PASS


def predict_batch(model, X_raw: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Dự đoán cho nhiều quan sát: risk score, cờ cảnh báo và khuyến nghị."""
    scores = fail_scores(model, X_raw)
    alerts = scores >= threshold
    return pd.DataFrame({
        "row_index": X_raw.index,
        "risk_score": scores,
        "threshold": threshold,
        "alert": alerts.astype(int),
        "recommended_action": np.where(alerts, ACTION_ALERT, ACTION_PASS),
    })


def assumed_cost(tp: int, fp: int, fn: int, tn: int, costs: dict) -> dict:
    """Chi phí giả định từ ma trận nhầm lẫn: tổng, trung bình mỗi quan sát, trên 1.000."""
    n_total = tp + fp + fn + tn
    total = costs["tp"] * tp + costs["fp"] * fp + costs["fn"] * fn + costs["tn"] * tn
    return {"total_cost": float(total), "emc": total / n_total, "cost_per_1000": total / n_total * 1000}
