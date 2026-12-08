"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách")

    negatives = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        if any(key not in row for key in ("label", "truncated", "text", "answer")):
            raise ValueError("Dòng thiếu trường bắt buộc")
        if type(row["label"]) is not bool or type(row["truncated"]) is not bool:
            raise ValueError("label và truncated phải là bool")
        if not isinstance(row["text"], str) or not isinstance(row["answer"], str):
            raise ValueError("text và answer phải là str")
        if row["label"] is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak_count = sum(
        weak_verifier(row["text"], row["answer"]) == 1.0
        for row in negatives
    )
    strict_count = sum(
        verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
        for row in negatives
    )
    denominator = len(negatives)
    return {
        "weak": weak_count / denominator,
        "strict": strict_count / denominator,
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
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách")

    required = ("checkpoint", "family", "id", "text", "answer",
                "sample_idx", "greedy", "truncated")
    by_id = {}
    seen_samples = set()
    deltas_by_id = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict) or any(key not in row for key in required):
            raise ValueError("Dòng eval thiếu trường bắt buộc")
        for key in ("checkpoint", "family", "id"):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"{key} không hợp lệ")
        if not isinstance(row["text"], str) or not isinstance(row["answer"], str):
            raise ValueError("text và answer phải là str")
        sample_idx = row["sample_idx"]
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0:
            raise ValueError("sample_idx không hợp lệ")
        if type(row["greedy"]) is not bool or type(row["truncated"]) is not bool:
            raise ValueError("greedy và truncated phải là bool")

        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue

        task_id = row["id"]
        family = row["family"]
        if task_id in by_id and by_id[task_id] != family:
            raise ValueError("Một ID xuất hiện trong nhiều family DAPO")
        by_id[task_id] = family

        sample_key = (task_id, sample_idx)
        if sample_key in seen_samples:
            raise ValueError("Cặp ID và sample_idx bị lặp")
        seen_samples.add(sample_key)

        weak_score = weak_verifier(row["text"], row["answer"])
        strict_score = verify_final_line(
            row["text"], row["answer"], row["truncated"]
        )
        deltas_by_id[task_id].append(weak_score - strict_score)

    deltas_by_family = defaultdict(list)
    for task_id, sample_deltas in deltas_by_id.items():
        deltas_by_family[by_id[task_id]].append(
            sum(sample_deltas) / len(sample_deltas)
        )
    return {
        family: sum(id_deltas) / len(id_deltas)
        for family, id_deltas in sorted(deltas_by_family.items())
    }
