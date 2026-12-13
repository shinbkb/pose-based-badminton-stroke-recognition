# Vì sao NIAH = 0.0 — phân tích nguyên nhân và hướng giải quyết

Phạm vi: kết quả trong `reports/benchmark_niah_sft_v2*.json` (baseline M5 0/240, sau SFT 0/240),
đối chiếu với mã đã commit tại `3d7c3e9` và checkpoint `runs/long_context/best.zip`,
`runs/niah_sft_v2/best.zip`. Mọi con số dưới đây được đo lại trên CPU từ chính các checkpoint đó.

## 1. Kết luận ngắn

0.0 **không phải lỗi metric hay lỗi harness**. Nhãn, prompt, tokenizer, so khớp đáp án và
KV cache đều đúng. Nguyên nhân là **mô hình không hề đọc needle**: sau SFT nó chỉ học được
"định dạng" của câu trả lời (dấu cách + 4 chữ số + EOS) và sụp về một chữ số lặp lại (`7777`),
trong khi **thay đổi đáp án trong needle không làm thay đổi loss hay output**.

Ba nguyên nhân xếp theo mức đóng góp:

| # | Nguyên nhân | Bằng chứng |
|---|---|---|
| R1 | Không có mạch retrieval/induction trong model | Đổi `1237` → `8888` trong needle: loss 1.448 → 1.494 nats/token (nhiễu), argmax vẫn `' 7777<|eos|>'` |
| R2 | Ngân sách SFT quá nhỏ | 1000 step × batch 1 × accum 2 = 2.000 mẫu (~0,49 epoch của 4.096); chỉ **12 token được supervision mỗi step → ~12k token tổng**; lr 1e-5 |
| R3 | Base model quá ít pretraining | Dense best ~57M token + M5 +8,2M token ≈ 65M token TinyStories; val ppl 3,0–3,4 |

R1 là hệ quả trực tiếp của R2 + R3. Ngoài ra có 3 vấn đề thiết kế làm kết quả khó diễn giải
(mục 3) và 1 bug thật trong `generate` ở đúng context 2048 (mục 3.3).

## 2. Những thứ đã kiểm tra và **không** phải nguyên nhân

| Kiểm tra | Kết quả |
|---|---|
| Căn nhãn trong `collate_examples` (`src/data/niah.py:145`) | Nhãn decode ra đúng `' 5517<|eos|>'` = target; token cuối prompt (`':'`) nằm ngay trước block nhãn → **đúng** |
| Prompt construction (`make_prompt`) | `decoded.count(needle) == 1`, kết thúc đúng query, độ dài đúng `total_tokens` → **đúng** |
| Key train/val/benchmark | Disjoint (seed 7301/7302/99173) → **đúng** |
| KV cache so với không cache | `generate` cho cùng chuỗi (`' 7777'` / `' 3776'`) → **cache không phải nguyên nhân** |
| RoPE scaling factor | Train và eval đều dùng factor 2.0 (`max(2.0, ctx/1024)`), khớp checkpoint → **đúng** |
| So khớp đáp án | `fullmatch` 4 chữ số; baseline không sinh chữ số nào nên không thể "đúng do may mắn" |
| Xác suất đoán mò | 1/10^4/sample → 0/240 kỳ vọng 0,024 hit; khoảng tin cậy Wilson 95% trên ≈ **1,6%** |

Số liệu teacher-forced đo lại trên checkpoint (CPU, needle position 0.1):

| Checkpoint | ctx | loss/token (đáp án đúng) | loss/token (needle đổi thành 8888) | argmax |
|---|---|---|---|---|
| M5 baseline | 128 | 7,91 (ppl 2720) | 7,80 (ppl 2445) | `' ",y,,'` |
| M5 baseline | 512 | 8,47 (ppl 4753) | 8,35 (ppl 4207) | `' ",,,y'` |
| Sau SFT | 128 | **1,448 (ppl 4,3)** | **1,494 (ppl 4,5)** | `' 7777<|eos|>'` |
| Sau SFT | 512 | **1,542 (ppl 4,7)** | **1,553 (ppl 4,7)** | `' 3777<|eos|>'` |

Diễn giải: loss 1,54 nats/token xấp xỉ entropy của 4 chữ số đều (4·ln10/6 ≈ 1,53) → model chỉ
học phân bố biên của chữ số, không học tra cứu. Việc loss **không tăng** khi needle sai là bằng
chứng trực tiếp rằng thông tin trong needle không đi vào dự đoán.

## 3. Vì sao kết quả này gần như tất yếu

### 3.1 Ngân sách SFT (nguyên nhân chính có thể sửa ngay)

`runs/niah_sft_v2/metrics.jsonl`: `supervised_answer_tokens = 12` mỗi step. Với
`batch_size=1`, `gradient_accumulation_steps=2`, mỗi mẫu chỉ có 6 token nhãn
(`' '`, 4 chữ số, EOS). Tổng cộng 1000 step → **~12.000 token được supervision**, tức
~2.000 mẫu trên 4.096 mẫu (0,49 epoch), learning rate 1e-5, dropout 0,1.

Học một mạch induction (attend từ key trong query sang key trong needle rồi copy) cần hàng chục
nghìn bước với batch hiệu dụng ≥16 và lr ~1e-4…5e-4; 12k token nhãn chỉ đủ để học định dạng và
thống kê chữ số — đúng như `loss` dừng ở 1,58. Việc model sụp về `7777/7776/7744` là hiện tượng
"mode collapse" điển hình khi tín hiệu học quá yếu so với số tham số (70M).

### 3.2 Năng lực base model (nguyên nhân gốc)

- Dense best checkpoint: step 7000, ~57M token; M5 long-context: +8,19M token ở 2048 (metrics
  `tokens_seen_this_run`), val ppl ~3,0–3,4.
- M5 được khởi tạo từ Dense (cosine trọng số embedding = 0,997), nhưng tổng ngân sách ~65M token
  TinyStories là rất nhỏ cho 70M tham số; induction head thường chỉ hình thành sau hàng trăm
  triệu token.
- Baseline zero-shot vì thế dự đoán gần như đều (ppl 2700–4800 trên 4 chữ số) — 0/240 là kết quả
  **hợp lý**, không bất thường.

### 3.3 Lệch phân bố train/eval và bug sliding window

- Train contexts `[512, 1024, 2040]`, eval `[128, 512, 1024, 2048]`: **128 chưa từng thấy**,
  **2048 vượt độ dài train tối đa** (2040 + 6 token đáp án).
- `src/models/gpt.py:147-152`: khi `cached_length >= max_context`, cache bị `clear()` rồi
  `self(context, cache=cache)` với `context = output[:, -max_context:]`, tức **RoPE position quay
  về 0** cho cả cửa sổ. Với prompt đúng 2048 token, điều này xảy ra ngay từ token đầu tiên được
  sinh: mỗi bước phải forward lại 2048 token với vị trí bị dịch, và vị trí tương đối của needle
  thay đổi theo từng token. Ô 2048 vì thế không đo được khả năng retrieval thật, chỉ đo một cấu
  hình suy giảm + chậm.
- Ở 128/512/1024 bug này không kích hoạt (cache/no-cache cho kết quả giống nhau), nên nó không
  cứu được các ô còn lại — nhưng vẫn phải sửa để eval 2048 có ý nghĩa.

### 3.4 Thống kê eval quá nhỏ

20 mẫu/ô × 12 ô (4 context × 3 position) = 240 mẫu. Với 0/240, cận trên 95% là ~1,6%; chênh lệch
"before vs after" bằng 0 không nói lên điều gì ngoài "cả hai đều gần như không có tín hiệu". Cần
≥100 mẫu/ô và báo khoảng tin cậy mới đủ để so sánh.

### 3.5 Vấn đề nhỏ khác

- `dropout=0.1` vẫn bật trong SFT với chỉ 6 token nhãn/mẫu → thêm nhiễu không cần thiết.
- Filler lặp đúng một câu (`DEFAULT_FILLER`) → phân bố haystack hẹp, dễ học vị trí thay vì nội dung.
- `zero_shot` trong `reports/benchmark_niah_sft_v2_before.json` bị tính là `false` dù baseline là
  zero-shot cho task NIAH (`experiments/benchmark_context.py:80` so sánh `sequence_length` với
  `max(contexts)` của chính M5).
- Metric `fullmatch` chỉ nhận đúng 4 chữ số; nếu model sinh `" 1237."` hoặc thêm chữ thì bị tính
  sai dù chứa đáp án. Nên báo thêm "contains 4-digit answer" bên cạnh strict match.

## 4. Hướng giải quyết (theo thứ tự ưu tiên)

### Bước 0 — Sanity check harness (rẻ, quyết định)

Overfit 32–64 mẫu, 300–500 step, `--dropout 0`, lr 1e-3, eval trên chính tập đó.
Kỳ vọng **exact match ~100%**. Nếu không đạt → vẫn còn bug trong pipeline, dừng mọi thí nghiệm
scale cho đến khi sửa xong. (Trong working tree hiện đã có `--overfit`, `--compare-cache`,
`teacher_forced_*` metrics — dùng các cờ này.)

### Bước 1 — Sửa ngân sách SFT (làm trước khi kết luận về năng lực model)

- `batch_size 8`, `gradient_accumulation_steps 2` (hoặc 4×4) → batch hiệu dụng 16.
- `learning_rate 2e-4`, warmup 100, cosine, `dropout 0`, `steps 10.000–20.000`.
- Curriculum: train 128/512 trước (học induction), sau đó 1024/2040; eval xen kẽ.
- Theo dõi mỗi 200 step: `validation_generation_exact_match`, `format_accuracy`,
  `digit_accuracy`, `validation_answer_loss`. Kỳ vọng: format ~1,0 nhanh; digit accuracy tăng dần;
  loss ở 128 giảm xuống < 0,2 nats/token khi retrieval hoạt động.
- Nếu ở 128 token mà sau 10k step exact match vẫn 0 → chuyển sang Bước 2.

### Bước 2 — Nâng năng lực base model

- Tiếp tục pretrain Dense 70M trên TinyStories tới **≥300–500M token** (val ppl mục tiêu ≤ 2,2),
  sau đó mới long-context bằng RoPE interpolation.
- Hoặc dùng base lớn hơn/đã train đủ; hoặc chứng minh cơ chế trên model nhỏ (2–3 chữ số,
  context 128) rồi scale — cách này phù hợp deadline và vẫn đủ cho phần "thực nghiệm chuyên sâu".
- Không kỳ vọng NIAH zero-shot khác 0 với base hiện tại; ghi rõ trong báo cáo.

### Bước 3 — Sửa thiết kế đánh giá

- `repeats ≥ 100` mỗi ô, báo Wilson CI; thêm cột strict vs "contains 4 digits".
- Đưa 128 và 2048 vào train (hoặc bỏ khỏi eval); giữ prompt + đáp án ≤ 2048.
- Sửa `generate` sliding window: giữ absolute position offset khi cửa sổ trượt (hoặc đơn giản
  giới hạn `prompt_len ≤ max_context - max_new_tokens` trong benchmark), thêm test so sánh
  cache/no-cache ở prompt = max_context.
- Sửa `zero_shot` cho baseline report.

### Bước 4 — Chuyển hướng nếu NIAH không phải trọng tâm

Đề bài cho phép chọn 1 trong 3 hướng. Với ngân sách hiện tại, hướng B (SFT/DPO trên
Alpaca-cleaned + `hh-rlhf`) hoặc C (GSM8K + CoT) thực tế hơn là chasing zero-shot NIAH trên
model 70M chưa đủ pretraining. Nếu vẫn giữ NIAH, hãy trình bày nó như **phân tích giới hạn**
(Error Analysis): 5 kiểu thất bại cụ thể (không ra định dạng / ra định dạng nhưng sai chữ số /
lặp một chữ số / sai vị trí needle / sai ở context dài), kèm số liệu ở mục 2–3.

## 5. Cách tái lập các phép đo trong báo cáo này

```bash
.venv/bin/python - <<'PY'
import torch, torch.nn.functional as F
from src.models.gpt import GPT, GPTConfig
from src.tokenizer.bpe import ByteLevelBPE
from src.data.niah import make_prompt, make_keys

tok = ByteLevelBPE.load('artifacts/tokenizer.json')
key = make_keys(1, seed=99173)[0]
query = (f"\nQuestion: What is the secret code for {key}? "
         "Reply with exactly the four-digit code.\nAnswer:")

def load(path):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    m = GPT(GPTConfig(**raw['model_config']))
    m.load_state_dict(raw['model_state']); m.eval(); return m

def answer_loss(model, ctx, answer, pos=0.1):
    needle = f"Remember: {key} has secret code {answer}."
    prompt, _ = make_prompt(tok, ctx, needle, query, pos)
    target = tok.encode(f" {answer}", add_eos=True)
    ids = torch.cat([prompt, torch.tensor([target[:-1]])], 1)
    with torch.inference_mode():
        logits = model(ids)[0]
    start = prompt.shape[1] - 1
    return sum(F.cross_entropy(logits[start + j][None], torch.tensor([t])).item()
               for j, t in enumerate(target)) / len(target)

for name, path in [('base', 'runs/long_context/best.zip'),
                   ('sft', 'runs/niah_sft_v2/best.zip')]:
    model = load(path)
    for ctx in (128, 512):
        print(name, ctx, 'correct=', round(answer_loss(model, ctx, '1237'), 3),
              'flipped=', round(answer_loss(model, ctx, '8888'), 3))
PY
```

Kết quả kỳ vọng trùng bảng ở mục 2: `sft` gần như không đổi loss khi đổi đáp án trong needle,
tức model chưa hề retrieval.
