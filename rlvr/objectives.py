"""Scalar exercises for grouped policy objectives."""

import math


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số -> ValueError. rewards rỗng -> ([], 0.0).
    # 2. Nếu scale="batch": batch_std = std mẫu (n - 1) của toàn bộ rewards.
    # 3. Với mỗi nhóm G phần tử liên tiếp:
    #        mean_g, std_g = trung bình và std mẫu của nhóm
    #        nếu std (theo scale) <= 1e-8: đếm là nhóm zero-std
    #        mẫu số: group -> std_g + eps, batch -> batch_std + eps, none -> 1
    #        advantage_i = (r_i - mean_g) / mẫu số   (mẫu số = 0 -> 0)
    # 4. return (advantages, số nhóm zero-std / số nhóm)
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là danh sách")
    if isinstance(G, bool) or not isinstance(G, int) or G <= 0:
        raise ValueError("G không hợp lệ")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale không hợp lệ")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError("eps không hợp lệ")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps ngoài miền")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G")

    values = []
    for reward in rewards:
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            raise ValueError("reward không hợp lệ")
        if not math.isfinite(reward):
            raise ValueError("reward không hữu hạn")
        values.append(float(reward))
    if not values:
        return [], 0.0

    def sample_std(items: list[float]) -> float:
        if len(items) <= 1:
            return 0.0
        mean = sum(items) / len(items)
        return math.sqrt(sum((item - mean) ** 2 for item in items) / (len(items) - 1))

    batch_std = sample_std(values) if scale == "batch" else 0.0
    advantages = []
    zero_std_count = 0
    group_count = len(values) // G

    for start in range(0, len(values), G):
        group = values[start:start + G]
        mean = sum(group) / G
        group_std = sample_std(group)

        if scale == "batch":
            std_for_count = batch_std
            denominator = batch_std + eps
        elif scale == "group":
            std_for_count = group_std
            denominator = group_std + eps
        else:
            std_for_count = group_std
            denominator = 1.0

        if std_for_count <= 1e-8:
            zero_std_count += 1
        if denominator == 0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend([(reward - mean) / denominator for reward in group])

    return advantages, zero_std_count / group_count


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError. eps_high None -> dùng eps_low.
    # 2. clipped = clamp(ratio, 1 - eps_low, 1 + eps_high)
    # 3. return -min(ratio * adv, clipped * adv)
    for name, value in (("ratio", ratio), ("adv", adv), ("eps_low", eps_low)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} không hợp lệ")
        if not math.isfinite(value):
            raise ValueError(f"{name} không hữu hạn")
    if ratio < 0:
        raise ValueError("ratio không hợp lệ")
    if eps_low < 0:
        raise ValueError("eps_low không hợp lệ")
    if eps_high is None:
        eps_high_value = eps_low
    else:
        if isinstance(eps_high, bool) or not isinstance(eps_high, (int, float)):
            raise ValueError("eps_high không hợp lệ")
        if not math.isfinite(eps_high) or eps_high < 0:
            raise ValueError("eps_high ngoài miền")
        eps_high_value = eps_high

    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high_value)
    return -min(ratio * adv, clipped * adv)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    # Pseudo-code
    # 1. Kiểm tra hình dạng, kiểu, mask chỉ 0/1, loss_type -> ValueError.
    # 2. kept_i = các token loss của completion i có mask = 1
    # 3. grpo: trung bình mỗi completion (rỗng -> 0), rồi trung bình các completion
    #    dapo: tổng mọi token giữ lại / tổng số token giữ lại (0 token -> 0.0)
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token và mask phải là danh sách")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải có cùng kích thước")
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type không hợp lệ")

    kept_per_completion = []
    dapo_numerator = 0.0
    dapo_denominator = 0
    for losses, completion_mask in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(completion_mask, list):
            raise ValueError("Mỗi hàng phải là danh sách")
        if len(losses) != len(completion_mask):
            raise ValueError("Hình dạng loss và mask không khớp")

        kept = []
        for loss, mask_value in zip(losses, completion_mask):
            if isinstance(loss, bool) or not isinstance(loss, (int, float)):
                raise ValueError("loss token không hợp lệ")
            if not math.isfinite(loss):
                raise ValueError("loss token không hữu hạn")
            if isinstance(mask_value, bool) or not isinstance(mask_value, int) or mask_value not in (0, 1):
                raise ValueError("mask phải là int 0 hoặc 1")
            if mask_value == 1:
                kept.append(float(loss))
        kept_per_completion.append(kept)
        dapo_numerator += sum(kept)
        dapo_denominator += len(kept)

    if loss_type == "dapo":
        return dapo_numerator / dapo_denominator if dapo_denominator else 0.0

    completion_means = [
        sum(kept) / len(kept) if kept else 0.0
        for kept in kept_per_completion
    ]
    return sum(completion_means) / len(completion_means) if completion_means else 0.0
