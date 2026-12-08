"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict
from collections.abc import Sequence


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)):
        raise ValueError("n, c và k phải là số nguyên.")
    if n < 1 or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(values, dict) for values in (a, b, families)):
        raise ValueError("a, b và families phải là dict.")
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải dương và seed phải là int.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("a, b và families phải có cùng ID không rỗng.")
    if any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise ValueError("Mọi ID phải là str không rỗng.")
    if any(not _finite_number(value) for value in a.values()) or any(
        not _finite_number(value) for value in b.values()
    ):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if any(not isinstance(family, str) or not family for family in families.values()):
        raise ValueError("Mọi family phải là str không rỗng.")

    deltas = {task_id: a[task_id] - b[task_id] for task_id in ids}
    ids_by_family = defaultdict(list)
    for task_id in sorted(ids):
        ids_by_family[families[task_id]].append(task_id)
    ordered_families = sorted(ids_by_family)
    estimate = math.fsum(deltas[task_id] for task_id in sorted(ids)) / len(ids)

    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        selected = []
        for family in ordered_families:
            family_ids = ids_by_family[family]
            selected.extend(
                deltas[family_ids[rng.randrange(len(family_ids))]]
                for _ in range(len(family_ids))
            )
        samples.append(math.fsum(selected) / len(selected))
    samples.sort()
    lo_index = math.ceil(0.025 * iters) - 1
    hi_index = math.ceil(0.975 * iters) - 1
    return estimate, samples[lo_index], samples[hi_index]


def _summary(rows: list[dict], k_list: tuple[int, ...]) -> dict:
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row)

    summary = {}
    for k in k_list:
        estimates = []
        for task_rows in by_id.values():
            sampled = [row for row in task_rows if not row["greedy"]]
            estimates.append(pass_at_k(len(sampled), sum(row["correct"] for row in sampled), k))
        summary[f"pass_at_{k}"] = math.fsum(estimates) / len(estimates)

    greedy_rows = [row for row in rows if row["greedy"]]
    summary.update(
        greedy_accuracy=math.fsum(row["correct"] for row in greedy_rows) / len(greedy_rows),
        format_rate=math.fsum(row["formatted"] for row in rows) / len(rows),
        truncation_rate=math.fsum(row["truncated"] for row in rows) / len(rows),
        mean_length=math.fsum(row["length"] for row in rows) / len(rows),
    )
    return summary


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if (not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes))
            or any(type(k) is not int or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải chứa các số nguyên dương duy nhất.")
    if not rows:
        return {}

    required = ("checkpoint", "family", "id", "sample_idx", "greedy",
                "formatted", "truncated", "correct", "length")
    grouped = defaultdict(list)
    family_by_group = {}
    sample_indexes = defaultdict(set)
    for row in rows:
        if not isinstance(row, dict) or any(key not in row for key in required):
            raise ValueError("Mỗi dòng phải chứa schema đánh giá đầy đủ.")
        if any(not isinstance(row[key], str) or not row[key]
               for key in ("checkpoint", "family", "id")):
            raise ValueError("checkpoint, family và id phải là str không rỗng.")
        if (type(row["sample_idx"]) is not int or row["sample_idx"] < 0
                or type(row["length"]) is not int or row["length"] < 0
                or type(row["correct"]) is not int or row["correct"] not in (0, 1)
                or type(row["greedy"]) is not bool
                or type(row["formatted"]) is not bool
                or type(row["truncated"]) is not bool):
            raise ValueError("Giá trị dòng đánh giá nằm ngoài miền hợp lệ.")
        group_key = (row["checkpoint"], row["id"])
        if group_key in family_by_group and family_by_group[group_key] != row["family"]:
            raise ValueError("Một ID trong checkpoint không thể thuộc nhiều family.")
        family_by_group[group_key] = row["family"]
        if row["sample_idx"] in sample_indexes[group_key]:
            raise ValueError("sample_idx bị trùng trong checkpoint và ID.")
        sample_indexes[group_key].add(row["sample_idx"])
        grouped[row["checkpoint"]].append(row)

    for checkpoint, checkpoint_rows in grouped.items():
        by_id = defaultdict(list)
        for row in checkpoint_rows:
            by_id[row["id"]].append(row)
        for task_rows in by_id.values():
            greedy_count = sum(row["greedy"] for row in task_rows)
            sampled_count = sum(not row["greedy"] for row in task_rows)
            if greedy_count != 1 or sampled_count < 1:
                raise ValueError("Mỗi cặp checkpoint/id cần mẫu thường và đúng một greedy.")
            if any(k > sampled_count for k in k_list):
                raise ValueError("k không được lớn hơn số mẫu thường của mỗi ID.")

    summaries = {}
    for checkpoint in sorted(grouped):
        checkpoint_rows = grouped[checkpoint]
        result = _summary(checkpoint_rows, tuple(k_list))
        families = defaultdict(list)
        for row in checkpoint_rows:
            families[row["family"]].append(row)
        result["by_family"] = {
            family: _summary(families[family], tuple(k_list))
            for family in sorted(families)
        }
        summaries[checkpoint] = result
    return summaries
