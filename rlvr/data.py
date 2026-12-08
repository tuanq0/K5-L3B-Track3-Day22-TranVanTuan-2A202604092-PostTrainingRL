"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash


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
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)

    if not isinstance(expr, str):
        raise TypeError("expr phải là str")

    pos = 0

    def skip_whitespace() -> None:
        nonlocal pos
        while pos < len(expr) and expr[pos].isspace():
            pos += 1

    def parse_number() -> tuple:
        nonlocal pos
        skip_whitespace()
        start = pos
        while pos < len(expr) and "0" <= expr[pos] <= "9":
            pos += 1
        if start == pos:
            raise ValueError("Cú pháp biểu thức không hợp lệ")
        return ("num", int(expr[start:pos]))

    def parse_factor() -> tuple:
        nonlocal pos
        skip_whitespace()
        if pos >= len(expr):
            raise ValueError("Cú pháp biểu thức không hợp lệ")
        if expr[pos] == "(":
            pos += 1
            node = parse_expression()
            skip_whitespace()
            if pos >= len(expr) or expr[pos] != ")":
                raise ValueError("Cú pháp biểu thức không hợp lệ")
            pos += 1
            return node
        if expr[pos] == "-":
            if pos + 1 >= len(expr) or not ("0" <= expr[pos + 1] <= "9"):
                raise ValueError("Cú pháp biểu thức không hợp lệ")
            pos += 1
            number = parse_number()
            return ("num", -number[1])
        if "0" <= expr[pos] <= "9":
            return parse_number()
        raise ValueError("Cú pháp biểu thức không hợp lệ")

    def parse_term() -> tuple:
        nonlocal pos
        node = parse_factor()
        while True:
            skip_whitespace()
            if pos >= len(expr) or expr[pos] != "*":
                return node
            pos += 1
            right = parse_factor()
            node = ("bin", "*", node, right)

    def parse_expression() -> tuple:
        nonlocal pos
        node = parse_term()
        while True:
            skip_whitespace()
            if pos >= len(expr) or expr[pos] not in "+-":
                return node
            op = expr[pos]
            pos += 1
            right = parse_term()
            node = ("bin", op, node, right)

    root = parse_expression()
    skip_whitespace()
    if pos != len(expr):
        raise ValueError("Cú pháp biểu thức không hợp lệ")

    def canonical(node: tuple) -> str:
        if node[0] == "num":
            return str(node[1])
        _, op, left, right = node
        left_text = canonical(left)
        right_text = canonical(right)
        if op in "+*":
            left_text, right_text = sorted((left_text, right_text))
        return "(" + left_text + op + right_text + ")"

    return canonical(root)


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
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}

    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách")
    if not isinstance(heldout_families, tuple):
        raise ValueError("heldout_families phải là tuple")
    if any(not isinstance(family, str) or not family for family in heldout_families):
        raise ValueError("heldout_families chứa họ không hợp lệ")
    heldout_set = set(heldout_families)

    candidates = {}
    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        if any(key not in row for key in ("id", "family", "expr", "prompt", "split")):
            raise ValueError("Dòng thiếu trường bắt buộc")
        row_id = row["id"]
        family = row["family"]
        expr = row["expr"]
        prompt = row["prompt"]
        original_split = row["split"]
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id không hợp lệ")
        if not isinstance(family, str) or not family:
            raise ValueError("family không hợp lệ")
        if not isinstance(expr, str):
            raise ValueError("expr không hợp lệ")
        if not isinstance(prompt, list):
            raise ValueError("prompt không hợp lệ")
        if original_split not in ("train_pool", "dev", "heldout"):
            raise ValueError("split không hợp lệ")
        if family not in heldout_set and original_split not in ("train_pool", "dev"):
            raise ValueError("Họ không heldout không được có split heldout")

        try:
            fingerprint = expr_fingerprint(expr)
            prompt_hash_value = prompt_hash(prompt)
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Dữ liệu dòng không hợp lệ")

        effective_split = "heldout" if family in heldout_set else original_split
        if effective_split not in ("train_pool", "dev"):
            effective_split = "heldout"
        candidates.setdefault(row_id, []).append(
            (split_priority[effective_split], canonical_row, row,
             prompt_hash_value, fingerprint)
        )

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids = set()
    seen_prompts = set()
    seen_fingerprints = set()
    for row_id in sorted(candidates):
        ordered = sorted(candidates[row_id], key=lambda item: (item[0], item[1]))
        for _, _, row, prompt_hash_value, fingerprint in ordered:
            if row_id in seen_ids:
                continue
            if prompt_hash_value in seen_prompts or fingerprint in seen_fingerprints:
                continue
            effective_split = "heldout" if row["family"] in heldout_set else row["split"]
            if effective_split not in ("train_pool", "dev"):
                effective_split = "heldout"
            result[effective_split].append(row)
            seen_ids.add(row_id)
            seen_prompts.add(prompt_hash_value)
            seen_fingerprints.add(fingerprint)
            break
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p không hợp lệ")
    if not math.isfinite(p) or p < 0 or p > 1:
        raise ValueError("p ngoài miền")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G không hợp lệ")
    if p == 0 or p == 1 or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates: list[dict]) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là danh sách")

    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrates phải là dict")
        if "id" not in row or "family" not in row or "c" not in row:
            raise ValueError("Dòng passrates thiếu trường bắt buộc")
        row_id = row["id"]
        family = row["family"]
        c = row["c"]
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id passrates không hợp lệ")
        if not isinstance(family, str) or not family:
            raise ValueError("family passrates không hợp lệ")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("c passrates không hợp lệ")
        if "n" in row:
            n = row["n"]
            if isinstance(n, bool) or not isinstance(n, int) or n != 8:
                raise ValueError("n passrates không hợp lệ")
        if row_id in by_id:
            raise ValueError("ID passrates lặp")
        by_id[row_id] = row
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
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n không hợp lệ")
    if isinstance(lo, bool) or not isinstance(lo, int):
        raise ValueError("lo không hợp lệ")
    if isinstance(hi, bool) or not isinstance(hi, int):
        raise ValueError("hi không hợp lệ")
    if not 0 <= lo <= hi <= 8:
        raise ValueError("Khoảng lo, hi không hợp lệ")
    if not isinstance(per_family, bool):
        raise ValueError("per_family không hợp lệ")

    by_id = _validate_passrates(passrates)
    if n == 0:
        return []

    eligible = [
        row for row in by_id.values()
        if lo <= row["c"] <= hi
    ]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ dòng đủ điều kiện")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    grouped = {}
    for row in eligible:
        grouped.setdefault(row["family"], []).append(row)
    family_names = sorted(grouped)
    result = []
    round_index = 0
    while len(result) < n:
        made_progress = False
        for family in family_names:
            family_rows = grouped[family]
            if round_index < len(family_rows):
                result.append(family_rows[round_index]["id"])
                made_progress = True
                if len(result) == n:
                    break
        if not made_progress:
            break
        round_index += 1
    return result


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if not isinstance(ids, list):
        raise ValueError("ids phải là danh sách")
    by_id = _validate_passrates(passrates)

    seen_ids = set()
    for row_id in ids:
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id không hợp lệ")
        if row_id in seen_ids:
            raise ValueError("ID lặp")
        seen_ids.add(row_id)
        if row_id not in by_id:
            raise ValueError("Thiếu ID")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G không hợp lệ")
    if not ids:
        return 0.0
    probabilities = [
        zero_std_prob(by_id[row_id]["c"] / 8, G)
        for row_id in ids
    ]
    return sum(probabilities) / len(probabilities)
