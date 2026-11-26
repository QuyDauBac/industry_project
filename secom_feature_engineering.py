"""Các bước feature engineering dùng trong ablation (notebook 04).

Mỗi lớp là một transformer của scikit-learn nên đặt được vào Pipeline và được
fit lại trong từng fold CV. Không lớp nào dùng nhãn y hay timestamp.

- SkewedColumnTransformer: biến đổi Yeo-Johnson cho các cột lệch mạnh.
- CorrelatedGroupMerger: gộp nhóm cột tương quan cao thành một cột.
- Missing indicator dùng sẵn `SimpleImputer(add_indicator=True)` của scikit-learn.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PowerTransformer


class SkewedColumnTransformer(BaseEstimator, TransformerMixin):
    """Biến đổi Yeo-Johnson cho các cột có |skewness| lớn hơn ngưỡng.

    Danh sách cột lệch và tham số lambda đều học từ dữ liệu fit (train của fold).
    Cột không lệch được giữ nguyên. Đầu vào không được có NaN (đặt sau imputer).
    """

    def __init__(self, skew_threshold: float = 2.0):
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.n_features_in_ = values.shape[1]
        column_skew = np.nan_to_num(skew(values, axis=0), nan=0.0)
        self.skewed_columns_ = np.flatnonzero(np.abs(column_skew) > self.skew_threshold)
        self.power_ = None
        if len(self.skewed_columns_) > 0:
            # Chuẩn hoá tạm trước khi tìm lambda để phép tối ưu ổn định với cột thang đo lớn
            self.power_ = PowerTransformer(method="yeo-johnson", standardize=True)
            self.power_.fit(values[:, self.skewed_columns_])
        return self

    def transform(self, X):
        values = np.array(X, dtype=float, copy=True)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Số cột khác với lúc fit")
        if self.power_ is not None:
            values[:, self.skewed_columns_] = self.power_.transform(values[:, self.skewed_columns_])
        return values


class CorrelatedGroupMerger(BaseEstimator, TransformerMixin):
    """Gộp các cột có |tương quan Pearson| lớn hơn ngưỡng thành một cột.

    Hai cột thuộc cùng nhóm nếu nối được với nhau qua các cặp |r| > ngưỡng
    (thành phần liên thông). Mỗi nhóm được thay bằng trung bình của các cột
    thành viên sau khi đổi dấu cho cùng chiều với cột đầu tiên của nhóm.
    Cột không thuộc nhóm nào được giữ nguyên. Nên đặt sau bước chuẩn hoá để
    các cột thành viên cùng thang đo. Nhóm học từ dữ liệu fit, không dùng nhãn.
    """

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        n_columns = values.shape[1]
        self.n_features_in_ = n_columns
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(values, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)

        # Union-find đơn giản để tìm thành phần liên thông
        parent = list(range(n_columns))

        def find(node):
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        rows, cols = np.where(np.triu(np.abs(corr) > self.threshold, k=1))
        for a, b in zip(rows, cols):
            root_a, root_b = find(int(a)), find(int(b))
            if root_a != root_b:
                parent[max(root_a, root_b)] = min(root_a, root_b)

        members = {}
        for column in range(n_columns):
            members.setdefault(find(column), []).append(column)

        self.groups_ = []   # danh sách (chỉ số cột, dấu) theo thứ tự cột đầu tiên của nhóm
        for root in sorted(members):
            columns = np.array(members[root])
            signs = np.where(corr[columns[0], columns] < 0, -1.0, 1.0)
            signs[0] = 1.0
            self.groups_.append((columns, signs))
        self.n_merged_groups_ = sum(len(columns) > 1 for columns, _ in self.groups_)
        self.n_columns_in_merged_groups_ = sum(len(columns) for columns, _ in self.groups_ if len(columns) > 1)
        self.n_features_out_ = len(self.groups_)
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Số cột khác với lúc fit")
        output = np.empty((values.shape[0], len(self.groups_)))
        for position, (columns, signs) in enumerate(self.groups_):
            output[:, position] = (values[:, columns] * signs).mean(axis=1)
        return output
