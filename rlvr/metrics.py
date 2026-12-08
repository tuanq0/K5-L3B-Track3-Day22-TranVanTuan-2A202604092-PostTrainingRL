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
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (n, c, k)):
        raise ValueError("n, c, k phải là int")
    if n < 1 or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Miền n, c, k không hợp lệ")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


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
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b và families phải là dict")
    ids = set(a)
    if not ids or ids != set(b) or ids != set(families):
        raise ValueError("a, b và families phải có cùng tập ID không rỗng")
    if any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise ValueError("ID không hợp lệ")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters <= 0:
        raise ValueError("iters phải là int dương")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed phải là int")

    deltas_by_family = defaultdict(list)
    for task_id in sorted(ids):
        family = families[task_id]
        if not isinstance(family, str) or not family:
            raise ValueError("family không hợp lệ")
        a_value = a[task_id]
        b_value = b[task_id]
        for value in (a_value, b_value):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Giá trị bootstrap không hợp lệ")
            if not math.isfinite(value):
                raise ValueError("Giá trị bootstrap không hữu hạn")
        deltas_by_family[family].append((task_id, a_value - b_value))

    ordered_families = [
        [delta for _, delta in sorted(deltas_by_family[family])]
        for family in sorted(deltas_by_family)
    ]
    original_deltas = [a[task_id] - b[task_id] for task_id in sorted(ids)]
    estimate = sum(original_deltas) / len(original_deltas)

    rng = random.Random(seed)
    bootstrap_means = []
    for _ in range(iters):
        sampled_deltas = []
        for family_deltas in ordered_families:
            family_size = len(family_deltas)
            sampled_deltas.extend(
                family_deltas[rng.randrange(family_size)]
                for _ in range(family_size)
            )
        bootstrap_means.append(sum(sampled_deltas) / len(sampled_deltas))

    bootstrap_means.sort()
    lo_index = math.ceil(0.025 * iters) - 1
    hi_index = math.ceil(0.975 * iters) - 1
    return estimate, bootstrap_means[lo_index], bootstrap_means[hi_index]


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
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes)):
        raise ValueError("k_list phải là một dãy số nguyên")
    ks = list(k_list)
    if (any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in ks)
            or len(set(ks)) != len(ks)):
        raise ValueError("k_list phải gồm các số nguyên dương duy nhất")
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách")
    if not rows:
        return {}

    required = ("checkpoint", "family", "id", "sample_idx", "greedy",
                "correct", "formatted", "truncated", "length")
    by_checkpoint = defaultdict(list)
    by_pair = {}
    seen_samples = set()

    for row in rows:
        if not isinstance(row, dict) or any(key not in row for key in required):
            raise ValueError("Dòng summary thiếu trường bắt buộc")
        for key in ("checkpoint", "family", "id"):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"{key} không hợp lệ")
        sample_idx = row["sample_idx"]
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0:
            raise ValueError("sample_idx không hợp lệ")
        if type(row["greedy"]) is not bool:
            raise ValueError("greedy phải là bool")
        if type(row["formatted"]) is not bool or type(row["truncated"]) is not bool:
            raise ValueError("formatted và truncated phải là bool")
        correct = row["correct"]
        if isinstance(correct, bool) or not isinstance(correct, int) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1")
        length = row["length"]
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("length phải là int không âm")

        checkpoint = row["checkpoint"]
        task_id = row["id"]
        pair_key = (checkpoint, task_id)
        family = row["family"]
        if pair_key in by_pair and by_pair[pair_key] != family:
            raise ValueError("Một cặp checkpoint và id có nhiều family")
        by_pair[pair_key] = family

        sample_key = (checkpoint, task_id, sample_idx)
        if sample_key in seen_samples:
            raise ValueError("sample_idx bị trùng trong một cặp checkpoint và id")
        seen_samples.add(sample_key)
        by_checkpoint[checkpoint].append(row)

    ordinary_counts = {}
    for pair_key in by_pair:
        pair_rows = [
            row for row in by_checkpoint[pair_key[0]]
            if row["id"] == pair_key[1]
        ]
        greedy_count = sum(row["greedy"] for row in pair_rows)
        ordinary_count = sum(not row["greedy"] for row in pair_rows)
        if greedy_count != 1 or ordinary_count < 1:
            raise ValueError("Mỗi cặp checkpoint và id cần mẫu thường và đúng một greedy")
        ordinary_counts[pair_key] = ordinary_count

    if any(k > count for k in ks for count in ordinary_counts.values()):
        raise ValueError("k không được lớn hơn số mẫu thường của mọi cặp")

    def summarize_group(group_rows: list[dict]) -> dict:
        ordinary_by_id = defaultdict(list)
        for item in group_rows:
            if not item["greedy"]:
                ordinary_by_id[item["id"]].append(item)

        summary = {}
        for k in ks:
            estimates = []
            for samples in ordinary_by_id.values():
                estimates.append(pass_at_k(
                    len(samples),
                    sum(item["correct"] for item in samples),
                    k,
                ))
            summary[f"pass_at_{k}"] = sum(estimates) / len(estimates)

        greedy_rows = [item for item in group_rows if item["greedy"]]
        summary["greedy_accuracy"] = sum(item["correct"] for item in greedy_rows) / len(greedy_rows)
        summary["format_rate"] = sum(item["formatted"] for item in group_rows) / len(group_rows)
        summary["truncation_rate"] = sum(item["truncated"] for item in group_rows) / len(group_rows)
        summary["mean_length"] = sum(item["length"] for item in group_rows) / len(group_rows)
        return summary

    summaries = {}
    for checkpoint in sorted(by_checkpoint):
        checkpoint_rows = by_checkpoint[checkpoint]
        checkpoint_summary = summarize_group(checkpoint_rows)
        family_rows = defaultdict(list)
        for row in checkpoint_rows:
            family_rows[row["family"]].append(row)
        checkpoint_summary["by_family"] = {
            family: summarize_group(family_rows[family])
            for family in sorted(family_rows)
        }
        summaries[checkpoint] = checkpoint_summary
    return summaries
