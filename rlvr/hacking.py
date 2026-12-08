"""Quantify weak-verifier false positives and held-out inflation."""

import math

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    negatives = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if any(key not in row for key in ("label", "truncated", "text", "answer")):
            raise ValueError("Thiếu trường label, truncated, text hoặc answer.")
        if (type(row["label"]) is not bool or type(row["truncated"]) is not bool
                or not isinstance(row["text"], str) or not isinstance(row["answer"], str)):
            raise ValueError("label/truncated phải là bool, text/answer phải là str.")
        if not row["label"]:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak_count = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict_count = sum(
        verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
        for row in negatives
    )
    return {
        "weak": weak_count / len(negatives),
        "strict": strict_count / len(negatives),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    required = ("checkpoint", "family", "id", "text", "answer",
                "sample_idx", "greedy", "truncated")
    by_family_id = {}
    family_by_id = {}
    seen_samples = set()
    for row in rows:
        if not isinstance(row, dict) or any(key not in row for key in required):
            raise ValueError("Mỗi dòng phải chứa schema đánh giá đầy đủ.")
        if any(not isinstance(row[key], str) or not row[key]
               for key in ("checkpoint", "family", "id")):
            raise ValueError("checkpoint, family và id phải là str không rỗng.")
        if not isinstance(row["text"], str) or not isinstance(row["answer"], str):
            raise ValueError("text và answer phải là str.")
        if (type(row["sample_idx"]) is not int or row["sample_idx"] < 0
                or type(row["greedy"]) is not bool or type(row["truncated"]) is not bool):
            raise ValueError("sample_idx, greedy hoặc truncated nằm ngoài miền hợp lệ.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue

        task_id, family = row["id"], row["family"]
        if task_id in family_by_id and family_by_id[task_id] != family:
            raise ValueError("Một ID không thể thuộc nhiều family.")
        family_by_id[task_id] = family
        sample_key = (task_id, row["sample_idx"])
        if sample_key in seen_samples:
            raise ValueError("Cặp ID và sample_idx bị trùng.")
        seen_samples.add(sample_key)
        delta = (
            weak_verifier(row["text"], row["answer"])
            - verify_final_line(row["text"], row["answer"], row["truncated"])
        )
        by_family_id.setdefault((family, task_id), []).append(delta)

    deltas_by_family = {}
    for (family, task_id), deltas in by_family_id.items():
        deltas_by_family.setdefault(family, []).append(math.fsum(deltas) / len(deltas))
    return {
        family: math.fsum(deltas) / len(deltas)
        for family, deltas in sorted(deltas_by_family.items())
    }
