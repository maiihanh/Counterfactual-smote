"""Counterfactual SMOTE với lỗi trả về của tìm kiếm nhị phân đã được sửa (KHÔNG thuộc bài báo).

Trong `_binary_search` gốc (original_repo/Counterfactual_SMOTE.py:65-69), nếu bước cuối cùng rơi vào
vùng an toàn của lớp thiểu số thì hàm trả về nhãn cố định "majority" (biến `last_class` không bao giờ
được cập nhật), nên `fit_resample` loại bỏ một mẫu hợp lệ. Mô tả trong bài báo là giữ điểm hợp lệ cuối
cùng tìm được trong vùng thiểu số và chỉ loại khi không bước nào chạm tới vùng đó. Lớp con này làm
đúng như vậy; phần còn lại (kiểm tra vùng an toàn, vòng lặp sinh mẫu) kế thừa nguyên vẹn.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "original_repo"))
from Counterfactual_SMOTE import CounterfactualSMOTE  # noqa: E402


class CounterfactualSMOTEFixed(CounterfactualSMOTE):

    def _binary_search(self, minority_sample, majority_neighbor):
        direction = minority_sample - majority_neighbor
        low, high = 0.0, 1.0
        last_valid = None
        boundary = self.k_neighbors // 2 + 1 if self.strategy == "flexible" else 1

        for _ in range(self.opt_steps):
            mid = 0.5 * (low + high)
            point = majority_neighbor + mid * direction
            d_maj, _ = self.majority_neighbors_model.kneighbors(point.reshape(1, -1), self.k_neighbors)
            d_min, _ = self.minority_neighbors_model.kneighbors(point.reshape(1, -1), self.k_neighbors)
            distances = np.concatenate([d_maj.ravel(), d_min.ravel()])
            n_majority = np.sum(np.argsort(distances)[: self.k_neighbors] < self.k_neighbors)

            if n_majority >= boundary:   # chưa an toàn -> tiến về phía mẫu thiểu số
                low = mid
            else:                        # an toàn -> ghi nhớ, lùi về phía biên quyết định
                high = mid
                last_valid = point

        if last_valid is None:
            return None, "majority"      # không bao giờ chạm vùng an toàn -> loại
        return last_valid, "minority"    # điểm an toàn gần biên nhất
