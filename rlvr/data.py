"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")

    tokens = []
    position = 0
    while position < len(expr):
        if expr[position].isspace():
            position += 1
            continue
        if "0" <= expr[position] <= "9":
            end = position + 1
            while end < len(expr) and "0" <= expr[end] <= "9":
                end += 1
            tokens.append(("number", expr[position:end], position, end))
            position = end
        elif expr[position] in "+-*()":
            tokens.append((expr[position], expr[position], position, position + 1))
            position += 1
        else:
            raise ValueError("Biểu thức có ký tự hoặc toán tử không hợp lệ.")

    index = 0

    def parse_factor():
        nonlocal index
        if index >= len(tokens):
            raise ValueError("Biểu thức không hoàn chỉnh.")
        token = tokens[index]
        if token[0] == "number":
            index += 1
            return str(int(token[1]))
        if token[0] == "-" and index + 1 < len(tokens):
            number = tokens[index + 1]
            if number[0] == "number" and token[3] == number[2]:
                index += 2
                return str(-int(number[1]))
        if token[0] == "(":
            index += 1
            value = parse_expression()
            if index >= len(tokens) or tokens[index][0] != ")":
                raise ValueError("Thiếu dấu ngoặc đóng.")
            index += 1
            return value
        raise ValueError("Toán hạng không hợp lệ.")

    def parse_term():
        nonlocal index
        value = parse_factor()
        while index < len(tokens) and tokens[index][0] == "*":
            index += 1
            right = parse_factor()
            left, right = sorted((value, right))
            value = f"({left}*{right})"
        return value

    def parse_expression():
        nonlocal index
        value = parse_term()
        while index < len(tokens) and tokens[index][0] in {"+", "-"}:
            op = tokens[index][0]
            index += 1
            right = parse_term()
            if op == "+":
                left, right = sorted((value, right))
                value = f"({left}+{right})"
            else:
                value = f"({value}-{right})"
        return value

    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    result = parse_expression()
    if index != len(tokens):
        raise ValueError("Biểu thức sai cú pháp.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("rows phải là list và heldout_families phải là tuple.")
    if any(not isinstance(family, str) or not family for family in heldout_families):
        raise ValueError("Họ held-out phải là chuỗi không rỗng.")

    priorities = {"heldout": 0, "dev": 1, "train_pool": 2}
    ordered = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng dữ liệu phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if (not isinstance(task_id, str) or not task_id
                or not isinstance(family, str) or not family
                or not isinstance(expr, str)
                or not isinstance(prompt, list)
                or any(not isinstance(message, dict) for message in prompt)
                or not isinstance(split, str) or split not in priorities):
            raise ValueError("Dòng dữ liệu có cấu trúc hoặc split không hợp lệ.")
        if family not in heldout_families and split not in {"train_pool", "dev"}:
            raise ValueError("Họ không held-out phải thuộc train_pool hoặc dev.")
        try:
            row_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
            prompt_digest = prompt_hash(prompt)
            fingerprint = expr_fingerprint(expr)
        except (TypeError, ValueError, RecursionError) as error:
            raise ValueError("Dòng dữ liệu không thể chuẩn hóa.") from error
        effective_split = "heldout" if family in heldout_families else split
        ordered.append((task_id, priorities[split], row_json,
                        row, prompt_digest, fingerprint, effective_split))

    ordered.sort(key=lambda item: (item[0], item[1], item[2]))
    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, row, prompt_digest, fingerprint, split in ordered:
        if (task_id in seen_ids or prompt_digest in seen_prompts
                or fingerprint in seen_exprs):
            continue
        result[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(prompt_digest)
        seen_exprs.add(fingerprint)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if (isinstance(p, bool) or not isinstance(p, (int, float))
            or not 0 <= p <= 1 or not math.isfinite(p)):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    return float(p ** G + (1 - p) ** G)


def _validated_passrates(passrates: list[dict]) -> dict[str, int]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id, family, count = row.get("id"), row.get("family"), row.get("c")
        if (not isinstance(task_id, str) or not task_id
                or not isinstance(family, str) or not family
                or isinstance(count, bool) or not isinstance(count, int)
                or not 0 <= count <= 8):
            raise ValueError("Dòng passrate không hợp lệ.")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("Passrate phải được đo trên tám mẫu.")
        if task_id in by_id:
            raise ValueError(f"ID passrate bị trùng: {task_id}")
        by_id[task_id] = count
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    for name, value in (("n", n), ("lo", lo), ("hi", hi)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} phải là số nguyên.")
    if (n < 0 or not 0 <= lo <= hi <= 8
            or not isinstance(per_family, bool)):
        raise ValueError("Tham số chọn ID nằm ngoài miền hợp lệ.")

    counts = _validated_passrates(passrates)
    family_by_id = {row["id"]: row["family"] for row in passrates}
    eligible = sorted(
        (task_id for task_id, count in counts.items() if lo <= count <= hi),
        key=lambda task_id: (abs(counts[task_id] - 4), task_id),
    )
    if len(eligible) < n:
        raise ValueError("Không đủ ID passrate thỏa điều kiện.")
    if n == 0:
        return []
    if not per_family:
        return eligible[:n]

    by_family = {}
    for task_id in eligible:
        by_family.setdefault(family_by_id[task_id], []).append(task_id)
    selected = []
    family_names = sorted(by_family)
    while len(selected) < n:
        for family in family_names:
            if by_family[family]:
                selected.append(by_family[family].pop(0))
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    counts = _validated_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    if any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise ValueError("Mỗi ID phải là chuỗi không rỗng.")
    if len(set(ids)) != len(ids):
        raise ValueError("Danh sách ID có phần tử trùng.")
    missing = [task_id for task_id in ids if task_id not in counts]
    if missing:
        raise ValueError(f"Không tìm thấy passrate cho ID: {missing[0]}")
    if not ids:
        zero_std_prob(0.0, G)
        return 0.0
    return sum(zero_std_prob(counts[task_id] / 8, G) for task_id in ids) / len(ids)
