# scdllm-lab

Mô phỏng cơ chế diffusion LM bán liên tục theo block, cảm hứng từ
*Into the Continuum: Efficient Semi-Continuous Diffusion LLMs*
([arXiv:2612.16310](https://arxiv.org/abs/2612.16310), nộp 10/12/2026).
Bài báo: chuyển AR LLM thành diffusion LM theo block với ít dữ liệu
huấn luyện bổ sung — mỗi block bắt đầu từ MASK rời rạc, vị trí chưa
chắc được tinh chỉnh qua trạng thái liên tục ngẫu nhiên được giữ lại
và sửa được, đủ tự tin mới commit thành token rời rạc, token đã
commit làm ngữ cảnh cho phần còn lại. Bản 7B dùng ~1,1B token huấn
luyện bổ sung (~1/41 ngân sách OpenWebText của ELF, tức ELF ~45,1B),
điểm tổng 63,89 trên 7 benchmark; trên HumanEval Plus / MBPP Plus
thắng Fast-dLLM v2 1,83 / 8,47 điểm với throughput 1,27× / 1,14×.

Đây là mô hình đồ chơi (numpy, không model thật), không tái lập số
liệu benchmark của bài báo. Block B=16 vị trí, vocab 64 embedding đơn
vị trong R^16, token thật là chuỗi Markov ưu tiên token giống token
trước (kappa) nên ngữ cảnh đã commit mang thông tin thật. Mỗi vị trí
có thang độ khó s_i log-normal; trạng thái liên tục x bắt đầu từ 0
(MASK), mỗi bước co về tín hiệu s_i·E[y_i] với tốc độ alpha cộng
nhiễu sigma_t giảm dần. Predictor là hậu nghiệm Bayes đúng thang
nhiễu của trạng thái (beta_t = maturity·s̄/v_t) cộng prior ngữ cảnh
eta·E[neighbour đã commit]; confidence là xác suất softmax của token
đứng đầu, commit khi vượt tau. Vì predictor đúng thang theo xây
dựng, mọi lệch hiệu chuẩn đo được đều đến từ cơ chế được bật thêm:
độ khó dị thể, prior ngữ cảnh, hay tự củng cố (lam: trạng thái bị
kéo về dự đoán hiện tại của chính nó). Đối chiếu: remask rời rạc
(không giữ trạng thái, chất lượng dự đoán cố định remask_q, chỉ tốt
lên nhờ ngữ cảnh), commit cố định k vị trí tự tin nhất mỗi bước,
commit tất cả ở cuối sau số bước cố định, và AR trái-sang-phải.

## Phát hiện chính

- **Đường cong tau có đầu gối rõ, và một cao nguyên ở dưới.** tau
  0,5 → 5,4 pass/block, accuracy 0,691; 0,7 → 6,9 / 0,816; 0,85 →
  8,0 / 0,891; 0,9 → 8,7 / 0,924; 0,95 → 9,4 / 0,956; 0,99 → 10,4 /
  0,984. tau 0,3 cho kết quả giống hệt 0,5: confidence tại thời điểm
  commit gần như không bao giờ nằm trong (0,3; 0,5) vì beta_t tăng
  nhanh theo bước — ngưỡng dưới vùng confidence khả thi là ngưỡng
  chết. Mỗi +0,05 tau ở vùng cao tốn ~0,7–1,0 pass đổi ~3 điểm
  accuracy.
- **Commit sớm không thắng commit-cuối ở cùng số pass trong mô hình
  này.** Biên accuracy-theo-pass: semi tau=0,85 đạt 0,891 ở 8,0 pass
  trong khi commit-tất-cả-sau-8-bước đạt 0,924; ở ~5,4 pass semi
  0,691 thua all-end 5 bước 0,769. Lý do: pass của block bị vị trí
  khó nhất quyết định, còn accuracy bị bước commit trung bình quyết
  định — commit sớm đóng băng vị trí dễ ở trạng thái chưa chín và
  đầu độc ngữ cảnh, trong khi lợi ích ngữ cảnh cho vị trí khó nhỏ
  hơn thiệt hại đó ở kappa/eta mặc định. Giá trị của commit sớm
  trong hệ thật phải đến từ chỗ mô hình này không có: KV cache cho
  token đã commit, thoát sớm theo block, hoặc ngữ cảnh hai chiều
  mạnh hơn nhiều.
- **Confidence mù trước độ khó dị thể.** Predictor giả định mọi vị
  trí khó như nhau (s̄). Khi spread log-normal của s_i tăng 0 → 0,4 →
  0,8 → 1,2, lỗi dự đoán từ confidence (trung bình 1−conf khi commit)
  đứng yên ~0,031–0,034 trong khi lỗi thật tăng 0,037 → 0,076 →
  0,206 → 0,364. Ở spread=0 gần như hiệu chuẩn đúng (0,031 so
  0,037); toàn bộ quá tự tin ở cấu hình mặc định (conf 0,926–0,997
  theo bin, accuracy thật 0,860–0,979) là do vị trí khó bị đối xử
  như vị trí trung bình. Hệ quả: ngưỡng tau toàn cục là công cụ cùn;
  ước lượng độ khó từng vị trí (hoặc hiệu chuẩn confidence theo
  norm trạng thái) mới là đòn bẩy.
- **Ngữ cảnh đã commit chỉ giúp khi tương quan thật đủ mạnh, và
  đầu độc đo được.** kappa=0 (token thật độc lập): eta 0→4 làm
  accuracy 0,911 → 0,902. kappa=10: eta 0→4 nâng 0,909 → 0,953 và
  giảm pass 9,0 → 7,4. Nhưng accuracy cạnh một commit sai luôn thấp
  hơn cạnh commit sạch (kappa=5, eta=4: 0,882 so 0,933) — prior
  ngữ cảnh khuếch đại cả hai chiều. eta tối ưu tăng theo kappa;
  chọn eta mà không đo kappa của dữ liệu là chọn mò.
- **Tự củng cố là cơ chế nguy hiểm nhất trong mô hình.** lam kéo
  trạng thái về embedding của dự đoán hiện tại: lam 0 → 0,15 → 0,3 →
  0,6 cho accuracy 0,924 → 0,874 → 0,780 → 0,374, trong khi lỗi dự
  đoán từ confidence không đổi (~0,031). Trạng thái tự xác nhận niềm
  tin của chính nó nên confidence tăng mà không có thông tin mới —
  đúng dạng hỏng mà ngưỡng commit không nhìn thấy. Endpoint
  reconstruction trong hệ thật có thành phần này; mức lam hiệu dụng
  của nó là thứ cần đo.
- **Lịch nhiễu quyết định sống còn, tốc độ tinh chỉnh thì không.**
  sigma hằng: 35,6 pass, accuracy 0,882 (trạng thái không bao giờ
  lắng xuống dưới ngưỡng). sigma tăng: 64 pass (chạm trần), 89,5%
  commit ép, accuracy 0,201. sigma giảm dần: 8,7 pass / 0,924.
  alpha 0,15 → 0,7 giảm pass 16,0 → 5,0 mà accuracy còn tăng nhẹ
  (0,929 → 0,943) vì ít bước nhiễu tích lũy hơn — trong mô hình này
  tinh chỉnh nhanh gần như miễn phí, giới hạn thật nằm ở chỗ khác
  (predictor không theo kịp trạng thái nhảy nhanh).
- **Block lớn gần như miễn phí theo pass, đắt theo tính toán.**
  B 4 → 64: pass/block chỉ 6,8 → 10,2 (thống kê cực trị của vị trí
  khó nhất, tăng chậm), token/pass 0,59 → 6,26, accuracy phẳng
  ~0,92. Nhưng mỗi pass xử lý cả block: token/pass là độ trễ, không
  phải FLOPs. Số throughput 1,14–1,27× của bài báo, nếu một pass
  block tốn bằng một pass AR một token, tương ứng ~12,6–14,0
  pass/block ở B=16 — tức hệ thật vận hành ở vùng tau cao / nhiều
  bước hơn nhiều so với điểm 1,84 token/pass ở đây, hoặc pass block
  đắt hơn pass AR đáng kể. Cả hai đều hợp lý; headline throughput
  không tự nó nói được cơ chế tiết kiệm ở đâu.
- **Remask rời rạc có vách đá theo chất lượng dự đoán cố định.**
  remask_q 0,4 → 62,7 pass (20,2% commit ép); 0,55 → 24,3; 0,7 →
  8,2 pass / 0,930 (ngang semi); 0,85 → 4,2 / 0,948. Không có trạng
  thái giữ lại, vị trí chỉ commit khi một lần rút tươi vượt tau hoặc
  ngữ cảnh đủ mạnh — dưới ngưỡng chất lượng, thời gian chờ bùng nổ.
  Trạng thái liên tục giữ lại chính là thứ xóa vách đá này: chất
  lượng tự chín theo thời gian thay vì chờ may rủi/ngữ cảnh.
- **Commit sửa được (biến thể ngoài bài báo) thắng lớn — kèm cảnh
  báo.** Cho phép token đã commit đổi khi một token khác sau đó vượt
  tau: tau=0,5 accuracy 0,691 → 0,943 ở cùng ~5,3 pass; tau=0,9 đạt
  0,999. Nhưng mô hình không tính giá của việc sửa: KV/ngữ cảnh phía
  sau đã tiêu thụ token cũ, và "đã commit" mất ý nghĩa ổn định mà
  hệ thống serving dựa vào. Đây là hướng đáng thử với chi phí sửa
  được mô hình hóa, không phải kết luận miễn phí.
- **Thứ tự commit ép trái-sang-phải hay ngẫu nhiên đều đắt.** Chỉ một
  vị trí đủ điều kiện mỗi bước: pass 8,7 → ~20,5, accuracy tăng lên
  ~0,987 chỉ vì mọi vị trí được tinh chỉnh lâu hơn. Tự do chọn vị trí
  tự tin nhất là phần lớn giá trị song song của block.

## Giới hạn

Token thật là chuỗi Markov trên embedding ngẫu nhiên, không có cú
pháp/ngữ nghĩa; predictor Bayes đúng thang là giả định mạnh (model
thật lệch thang theo cách riêng). Tín hiệu s_i·E[y_i] cố định theo
vị trí — không có tương tác nội dung giữa các vị trí chưa commit
ngoài prior ngữ cảnh eta. Chi phí tính toán mỗi pass, KV cache, và
giá sửa commit đều không được mô hình hóa; token/pass chỉ là độ trễ
theo số pass. Chưa mô phỏng: tau thích ứng theo độ khó ước lượng,
commit theo ngân sách pass của block (deadline cứng + phân bổ),
ngữ cảnh từ block trước dài hơn một token, và lam hiệu dụng đo từ
endpoint reconstruction thật.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test
python3 benchmarks/bench_scdllm.py      # 10 bảng, ~29 giây
```

Cần numpy. Mọi bảng dùng seed cố định, tái lập được.

## English summary

Toy simulation of SC-dLLM (arXiv:2612.16310): blockwise
semi-continuous diffusion where unresolved positions keep a retained
continuous state and commit to discrete tokens above a confidence
threshold tau. The predictor is the exact Bayes posterior for the
state noise, so all measured miscalibration comes from mechanisms
switched on explicitly. Findings: the tau curve has a clear knee
(0.5 -> 5.4 passes/block at 0.691 accuracy; 0.9 -> 8.7 at 0.924;
0.99 -> 10.4 at 0.984) and a dead zone below feasible confidence;
early committing does not beat commit-all-at-end at equal passes in
this toy (0.891 vs 0.924 at 8 passes), so its real value must come
from KV caching / early exit / stronger bidirectional context;
confidence is blind to difficulty heterogeneity (predicted error
stays ~0.031 while actual error grows 0.037 -> 0.364 as difficulty
spread goes 0 -> 1.2); committed context only helps when true token
correlation is strong, and poisoning next to wrong commits is
measurable (0.882 vs 0.933); self-reinforcement of the state toward
its own prediction is the most dangerous mechanism (lambda 0.6 drops
accuracy to 0.374 with predicted error unchanged); the noise
schedule is existential (constant sigma: 35.6 passes; growing:
89.5% forced commits) while refinement rate is nearly free; block
passes grow only 6.8 -> 10.2 for B=4 -> 64 (hardest-position
statistics), so tokens/pass is latency, not FLOPs — the paper's
1.14-1.27x throughput implies ~12.6-14.0 passes per 16-token block
if a block pass cost one AR pass; discrete remasking has a cliff in
fixed prediction quality (62.7 passes at q=0.4 vs 8.2 at q=0.7)
that retained continuous state removes; revisable commits (a variant
outside the paper) gain a lot (0.691 -> 0.943 at tau=0.5) but the
cost of invalidating downstream context is not modeled.
