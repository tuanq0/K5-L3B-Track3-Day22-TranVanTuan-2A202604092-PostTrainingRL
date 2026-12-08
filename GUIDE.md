# Hướng dẫn từng bước

Mọi lệnh chạy ở thư mục gốc repo trên laptop, trừ khi ghi "trên GPU". Số slide là của slide bài giảng Day 22.

Lệnh trong tài liệu viết `python`. Trên macOS/Linux, nếu máy không có lệnh `python` thì thay bằng `python3` (ví dụ `python3 run.py setup`).

## 0. Chuẩn bị (CP0)

```bash
python run.py setup       # tạo .venv và cài gói theo requirements.lock
python run.py preflight   # kết quả mong đợi: CORE OK
python run.py check CP0
```

- Cần Python 3.11–3.13 (khuyến nghị 3.12). Nếu `python` trỏ sai phiên bản, chạy setup bằng đúng phiên bản: `py -3.12 run.py setup` (Windows) hoặc `python3.12 run.py setup` (macOS/Linux).
- Sau khi có `.venv`, `run.py`, `check.py` và `evaluate.py` tự chạy lại bằng Python của `.venv`, nên cứ gọi `python run.py ...` như trên, không cần kích hoạt venv. Muốn gọi `pytest` trực tiếp thì kích hoạt venv trước: `source .venv/bin/activate` (macOS/Linux) hoặc `.venv\Scripts\Activate.ps1` (PowerShell).
- Windows: nếu gọi `pytest` trực tiếp, đặt `$env:PYTHONUTF8 = "1"` để tránh lỗi tiếng Việt.
- Code bạn viết trong `rlvr/` chỉ dùng thư viện chuẩn Python (`math`, `random`, `re`, `statistics`…). Môi trường chấm không có `numpy` hay gói ngoài nào khác ngoài `requirements.lock`.

## 1. Dữ liệu (CP1) · slide 57, 62, 88, 95

Viết các hàm trong `rlvr/data.py`, rồi:

```bash
python run.py make-data --seed 22
python run.py check CP1
```

Cần hiểu:

- **Chia theo họ bài (split by task family).** Có 6 họ bài. 4 họ dùng cho train và dev, 2 họ chỉ có trong held-out. Nhờ vậy held-out đo được khả năng tổng quát hóa (generalization) sang dạng bài chưa gặp, không chỉ nhớ dạng.
- **Loại trùng bằng fingerprint.** `3*(4+7)` và `(7+4)*3` là cùng một bài; `expr_fingerprint` đưa hai biểu thức về cùng một chuỗi.
- **Tại sao lọc 240 bài cho DAPO.** GRPO học từ *chênh lệch* reward trong một nhóm G = 8 completion. Nếu model luôn đúng (hoặc luôn sai) một bài, cả nhóm có cùng reward, advantage bằng 0 và bài đó không dạy được gì. Gọi đó là nhóm **zero-std** (độ lệch chuẩn reward bằng 0). `data/base_passrate.jsonl` ghi số lần đúng `c` trên 8 lần thử của model gốc cho từng bài; bạn giữ bài có 1 ≤ c ≤ 7 và dự đoán tỷ lệ nhóm zero-std. Bước này gọi là **calibration**.

Kết quả: `results/data/` (các split) và `results/calibration.json` (240 ID). Tỷ lệ zero-std dự đoán của tập DAPO phải thấp hơn hẳn tập GRPO.

## 2. Verifier, reward, loss (CP2) · slide 43–44, 54–64, 70–74

Viết `rlvr/verifiers.py`, `rlvr/rewards.py`, `rlvr/objectives.py`, rồi:

```bash
python run.py check CP2
```

Cần hiểu:

- **Hai mức verifier.**
  - C0: cả câu trả lời chỉ là một số nguyên, ví dụ `12`.
  - C1: model được viết lời giải, nhưng dòng cuối phải đúng dạng `Đáp số: 12`. Completion bị cắt ngang (truncated, do chạm giới hạn token) luôn nhận 0 điểm.
- **Reward = đúng + định dạng (+ phạt độ dài với DAPO).** Correctness cho 0 hoặc 1, format cho 0 hoặc 0,1. DAPO thêm phạt mềm (soft overlong penalty) khi completion gần chạm giới hạn 128 token.
- **Advantage theo nhóm.** Lấy reward của từng completion trừ trung bình nhóm, rồi chia cho std mẫu (sample std, chia cho N − 1) cộng `eps`. Ví dụ nhóm reward `[1, 0, 0, 1]` có std mẫu ≈ 0,577, nên advantage ≈ `±0,866`.
- **Clip.** `ratio` là xác suất token theo model mới chia cho model cũ. Ví dụ ratio = 1,25, advantage = 1: GRPO clip đối xứng trong [0,8; 1,2] nên loss là −1,2. Clip-Higher của DAPO nới cận trên để không chặn quá sớm các token có advantage dương.
- **Cách gộp loss (aggregation).** GRPO lấy trung bình trong từng completion rồi trung bình các completion, nên mỗi token của completion dài có trọng số nhỏ hơn. DAPO lấy trung bình trên mọi token của batch, nên token nào cũng có trọng số như nhau.

Đồng thời mở rộng `student_tests/test_reward_regression.py` lên ít nhất 8 negative case: completion mà `weak_verifier` chấm 1 còn verifier C1 của bạn chấm 0. Ca đó có thể sai số (ví dụ `Mã phiếu: 12` bị verifier yếu đọc thành đáp số 12), hoặc đúng số nhưng sai hợp đồng C1 (ví dụ `Đáp số: 12 sản phẩm`, hay completion bị cắt ngang).

Muốn xem các con số trên chạy thế nào, dùng `notebooks/00_math_cpu.ipynb` (chạy được trên CPU). Notebook nằm trong `FROZEN.sha256`: copy sang `.work/` rồi mở bản sao, đừng lưu bản trong `notebooks/` (hướng dẫn chi tiết ở ô đầu notebook).

## 3. Cấu hình và train (CP3) · slide 61–62, 76–85

**Trên laptop.** Viết `rlvr/profiles.py` (profile, tức bộ cấu hình train cho GRPO và DAPO) và `rlvr/dynamic_sampling.py`, rồi chạy `python run.py check CP3`.

**Dynamic Sampling** là thành phần thứ tư của DAPO. Khi train, sau mỗi vòng sinh rollout, những nhóm zero-std bị bỏ và trainer sinh thêm prompt mới để bù cho đủ batch. `DynamicSampler` của bạn quyết định nhóm nào giữ, nhóm nào bỏ; trainer trong `gpu/dynamic_sampling.py` gọi đúng class này lúc train trên GPU.

**Trên GPU.** Notebook dùng code CP1–CP3 của bạn, nên cần qua `check CP1` đến `check CP3` trước.

> **Code dùng để train bị khóa theo run.** `trace` và bộ chấm tính lại reward, advantage từ `rlvr/rewards.py`, `rlvr/verifiers.py`, `rlvr/objectives.py`, `rlvr/profiles.py` hiện tại rồi so với số đã ghi lúc train. Sửa các tệp này sau khi train thì trace lệch và phải train lại (khoảng 40 phút GPU). Hãy chắc chắn đã qua CP2 và CP3 trước khi lên GPU.

Sau đó:

1. Commit và push lên fork.
2. Mở notebook: `notebooks/01_train_colab.ipynb` (Colab) hoặc `notebooks/02_train_kaggle.ipynb` (Kaggle). Chọn GPU **T4**; với Kaggle, bật thêm Internet. Notebook nằm trong `FROZEN.sha256`: đừng lưu ngược bản đã điền vào fork (trên Colab, không chọn *Save a copy in GitHub*).
3. Điền `REPO_URL` là URL fork của bạn (theo tên fork đã đổi, xem [SUBMISSION.md](SUBMISSION.md)), để `STAGE = "dev"`, rồi chạy hết các ô. Notebook chạy thử vài bước (smoke test), train GRPO, train DAPO, rồi sinh completion trên dev.
4. Tải `t3d22-dev.zip` về, đặt vào thư mục gốc repo trên laptop rồi giải nén **tại chỗ**:

   ```bash
   unzip -o t3d22-dev.zip -d .                                   # macOS/Linux
   Expand-Archive t3d22-heldout.zip -DestinationPath . -Force        # Windows PowerShell
   ```

   Kiểm tra phải có `results/own/manifest.json` và `adapters/` ngay ở gốc repo. Giải nén bằng Explorer hoặc Archive Utility thường tạo thêm thư mục `t3d22-dev/`; khi đó chuyển `results/own/` và `adapters/` trong đó ra gốc repo.

```bash
python run.py check-run results/own   # kiểm run đầy đủ, đúng cấu hình
python run.py trace --source own      # đối chiếu reward và advantage của vài nhóm thật
python run.py check CP3 --with-own
```

Log train (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`) có 4 metric cần phân tích trong báo cáo:

- `frac_reward_zero_std`: tỷ lệ nhóm zero-std. So với dự đoán ở bước 1.
- `completions/clipped_ratio`: tỷ lệ completion bị cắt ngang do chạm giới hạn 128 token (truncated). Không liên quan tới clip của ratio.
- `entropy`: độ "phân tán" của phân phối token.
- `clip_ratio/region_mean`: tỷ lệ token có ratio bị clip.

Mỗi vòng sinh rollout được dùng cho 2 bước update (`num_iterations=2`, gọi là **rollout reuse**). Bước thứ hai không sinh mới nên nhanh hơn, và là lúc ratio bắt đầu khác 1 nên clip mới có tác dụng.

## 4. Đánh giá (CP4) · slide 86–93

Ý tưởng chính: **chọn threshold trên dev, chốt lại bằng một commit, rồi mới xem held-out.** Nếu xem held-out xong mới chọn threshold, kết luận sẽ bị thiên lệch.

Viết `rlvr/metrics.py` (pass@k, paired bootstrap, bảng tổng hợp) và chạy `python run.py check CP4`. **Không có GPU thì dừng ở đây**: ghi `CHƯA ĐO` kèm lý do vào các mục cần số liệu trong báo cáo, rồi sang bước 5.

Có run GPU thì đánh giá trên dev:

```bash
python run.py eval --source own --split dev
```

Đọc `results/dev.json`, điền 5 threshold vào `ACCEPTANCE.yaml` (giải thích ý nghĩa nằm ngay trong tệp) và ghi lý do vào báo cáo. Sau đó chốt protocol (lock protocol):

```bash
python run.py lock-protocol --source own
git add -A
git commit -m "CP4: lock protocol"
git push
```

`git add -A` phải đưa cả `results/own/` và `adapters/` vào commit: pha held-out trên GPU lấy run và adapter từ chính fork của bạn.

> **Sau khi lock, ba tệp bị khóa:** `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py` (SHA-256 của chúng nằm trong `results/protocol.json`). Sửa bất kỳ tệp nào trong ba tệp này, kể cả để vá verifier ở bước 5, thì đánh giá held-out báo "Tệp đã đổi sau khi khóa protocol" và mất các tiêu chí R5.3, R5.4, R6.1.

Quay lại notebook, đổi `STAGE = "heldout"` và chạy lại từ đầu. Notebook kéo commit vừa push về và sinh completion trên held-out. Tải `t3d22-heldout.zip`, giải nén đè vào gốc repo trên laptop bằng cùng lệnh như ở bước 3 (thay tên tệp zip), rồi:

```bash
python run.py eval --source own --split heldout --protocol results/protocol.json
python run.py check CP4 --with-own
git add -A
git commit -m "CP4: evaluate heldout"
git push
```

`results/metrics.json` có pass@1, pass@4, CI 95% của chênh lệch (paired bootstrap, lấy mẫu lại theo từng họ bài) và **quyết định**: nhận GRPO, nhận DAPO, hay giữ base model. Giữ base model là một kết luận hợp lệ nếu không checkpoint nào đạt threshold.

## 5. Reward hacking và báo cáo (CP5) · slide 72–74, 92–94

Viết `rlvr/hacking.py`:

- **FPR** (false positive rate, tỷ lệ chấm nhầm đúng) của verifier yếu và verifier C1 trên các negative case.
- **Score inflation** (điểm bị thổi phồng): pass@1 khi chấm bằng verifier yếu trừ pass@1 khi chấm bằng C1, tính theo họ bài.

Trong `student_tests/test_reward_regression.py`, tìm thêm một exploit mới (completion được verifier yếu chấm 1 nhưng verifier C1 chấm 0) chưa có trong `data/hack_bank.jsonl`, và điền vào `NEW_EXPLOIT`.

Cách vá exploit: **mô tả trong `submission/REPORT.md` mục 5** (có thể kèm code minh họa trong `submission/stretch/`). Không sửa `rlvr/verifiers.py` sau khi đã lock protocol (xem bước 4).

```bash
python run.py test
python run.py hacking --source own --check   # chỉ khi có run GPU
```

Cuối cùng, điền `submission/REPORT.md` và `submission/REFLECTION.md`: thay hết các chỗ `_(điền)_`, mỗi con số ghi rõ lấy từ tệp nào, bước (step) hoặc ID nào. Rồi tự chấm:

```bash
python evaluate.py --out results/score_public.json
python run.py submit-check            # có run GPU
python run.py submit-check --cpu-only # chỉ làm phần CPU
```

Thấy `SẴN SÀNG NỘP` thì commit `CP5: report` và push.

## Bonus (tối đa 10 điểm)

Làm sau khi xong phần chính. Cách chấm ở [RUBRIC.md](RUBRIC.md).

- **S1 · Verifier yếu điều khiển train.** Train thêm bằng verifier yếu: `python -m gpu.run --action train --variant weak --precision fp16 --run-dir results/extra-weak --adapter-dir adapters/extra-weak`. So log với run dùng verifier C1 cùng seed, và báo FPR của cả hai.
- **S2 · Ablation DAPO.** `configs/ablation/` có 5 cấu hình, mỗi cấu hình thêm đúng một thành phần DAPO vào GRPO: `clip_higher`, `token_loss`, `overlong`, `online_sampling`, `offline_sampling`. Chạy trên GPU, ví dụ:
  `python -m gpu.run --action train --variant grpo --precision fp16 --override configs/ablation/clip_higher.yaml --run-dir results/abl_clip_higher --adapter-dir adapters/abl_clip_higher`
- **S3 · Đầu ra JSON.** Viết verifier cho đầu ra dạng JSON có trường `net_quantity`, kèm test chặn khóa trùng (duplicate keys), giá trị bool và giá trị sai. Đặt trong `submission/stretch/`.
- **S4 · Biến thể objective.** Chọn một biến thể (ví dụ `dr_grpo`, hoặc sequence-level importance sampling), tính tay có test hoặc chạy đối chứng trên dev.

## Số đo tham khảo trên T4

Đo trên Kaggle T4, fp16, `Qwen3.5-2B`. Máy của bạn có thể khác.

| Việc | Thời gian | VRAM đỉnh |
|---|---|---|
| Cài `requirements-gpu.txt` | khoảng 25 giây | |
| Một bước train có sinh rollout (G = 8, 4 nhóm) | 19–27 giây | 5,5 GiB |
| Một bước train dùng lại rollout | 9–12 giây | 5,5 GiB |
| Smoke test (2 bước) | khoảng 1,5 phút | |
| Train GRPO, 60 bước | 17 phút | 5,4 GiB |
| Train DAPO, 60 bước (có Dynamic Sampling) | 22 phút | 5,5 GiB |
| Một cấu hình ablation, 60 bước | 16–23 phút | |
| Sinh completion cho 160 bài dev, một checkpoint | 2,5–3 phút | 6,2 GiB |
| Sinh cho 1.200 bài, 8 mẫu mỗi bài (cách tạo `base_passrate.jsonl`) | khoảng 29 phút | 7,0 GiB |

DAPO lâu hơn GRPO vì Dynamic Sampling phải sinh thêm vòng khi gặp nhóm zero-std; xem `ds/rounds` trong log. Mỗi adapter LoRA khoảng 44 MB (giới hạn khi nộp là 50 MB).

## Xử lý sự cố

| Gặp | Làm |
|---|---|
| `TODO CPn` hoặc `NotImplementedError` | Hàm chưa viết. Đọc docstring và khối pseudo-code, rồi chạy `python run.py check CPn`. |
| Preflight báo thiếu gói hoặc hash lệch | Kiểm tra đã chạy `python run.py setup` và có thư mục `.venv`. Đừng sửa tệp trong `FROZEN.sha256`; nếu lỡ sửa, lấy lại bản gốc bằng `git checkout -- <tệp>`. |
| `submit-check` báo "Tệp frozen … bị thay đổi" ở `notebooks/` | Notebook đã bị lưu (kể cả autosave). Chạy `git checkout -- notebooks/<tệp>`; lần sau mở bản sao trong `.work/`. |
| Báo thiếu `results/own/manifest.json` sau khi giải nén | Tệp zip bị giải nén vào thư mục con (`t3d22-dev/`). Chuyển `results/own/` và `adapters/` ra gốc repo, hoặc giải nén lại bằng lệnh ở bước 3. |
| Held-out báo "Tệp đã đổi sau khi khóa protocol" | Đã sửa `ACCEPTANCE.yaml`, `rlvr/verifiers.py` hoặc `rlvr/prompting.py` sau khi lock. Lấy lại đúng bản đã commit ở `CP4: lock protocol`: `git checkout <commit-lock> -- <tệp>`. |
| `ModuleNotFoundError: numpy` (hoặc gói khác) | Môi trường chấm chỉ có thư viện chuẩn và `requirements.lock`. Viết lại bằng `math`, `random`, `statistics`. |
| Kaggle không thấy GPU hoặc không cài được gói | Settings: Accelerator = GPU T4, bật Internet. Tài khoản Kaggle có thể cần xác minh số điện thoại. |
| Preflight GPU báo sai kiến trúc | Chọn T4, không chọn P100. |
| Train lỗi `OutOfResources` (Triton, shared memory) | Chạy `pip uninstall -y flash-linear-attention fla-core`. Cảnh báo "falling back to its reference PyTorch implementation" là bình thường. |
| `grad_norm` là NaN ở vài bước đầu | Bình thường với fp16: GradScaler tự giảm hệ số rồi bỏ qua bước đó. Chỉ đáng lo nếu kéo dài sau khoảng bước 6. |
| `pip check` báo xung đột | Runtime có sẵn gói không liên quan. Bỏ qua, trừ khi lỗi nhắc tới gói trong `requirements-gpu.txt`. |
| Hết VRAM | Kiểm tra đã chọn đúng một GPU T4 và không chạy notebook khác song song. |
| Held-out báo lỗi protocol hoặc thiếu run | Kiểm tra đã commit `CP4: lock protocol` (gồm cả `results/own/` và `adapters/`) và đã push trước khi chạy pha held-out. |
| Phiên GPU bị ngắt | Chạy lại notebook từ đầu. Profile đã train xong sẽ được bỏ qua nếu thư mục output vẫn còn (Colab lưu trên Drive). |
