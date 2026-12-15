# Chạy highway_gpu trên Kaggle (2×T4)

## Chuẩn bị một lần trên laptop

1. Tạo gói: `python scripts/package_kaggle.py` → `dist/highway_gpu_kaggle.zip`, khoảng 3 MB.
   Gói có code, cấu hình, bản ghi highway-v0 của laptop (`hgpu/reference.npz`), test và notebook.
2. Trên Kaggle: **Datasets → New Dataset**, kéo thả file zip, đặt tên, ví dụ `highway-gpu-code`, chọn **Private**.
   Kaggle tự giải nén zip.
3. Tài khoản phải xác minh số điện thoại thì mới bật được GPU và Internet.

## Mỗi phiên

1. **Code → New Notebook → File → Import Notebook**, chọn `kaggle_notebook.ipynb` trong gói (chỉ cần lần đầu;
   các phiên sau mở lại notebook đó).
2. Ở bảng bên phải:
   - **Accelerator: GPU T4 x2**
   - **Internet: On** (để `pip install` các phiên bản đã ghim)
   - **Environment: Pin to original environment**. Nếu Kaggle đổi image giữa các phiên, phiên bản thư viện đổi và
     checkpoint sẽ không được dùng tiếp (trainer báo lỗi chứ không train sai).
   - **Add Input**: dataset `highway-gpu-code`. Từ phiên thứ hai: thêm cả **output của phiên trước** của chính
     notebook này (Add Input → Your Work → notebook → version mới nhất).
   - Ở ô đầu: **phiên đầu tiên** đặt `FIRST_SESSION = True`; **từ phiên thứ hai** đặt lại `False`. Quên gắn
     output của phiên trước (với `False`), hoặc quên đặt lại `False` khi đã gắn nó, thì ô đầu dừng notebook ngay và
     nói lý do. Ô đầu không phân biệt được một trường hợp: để `True` **và** quên gắn output của phiên trước; khi đó
     notebook train lại từ đầu. Vì vậy trước mỗi phiên từ thứ hai, kiểm cả hai: output của version gần nhất đã gắn,
     và `FIRST_SESSION = False`.
3. Chạy lần lượt các ô:

   | Ô | Làm gì | Kết quả mong đợi |
   |---|---|---|
   | 1. Cài thư viện | `pip install` highway-env 1.12.2, gymnasium 1.4.0, numpy 2.5.5 (torch giữ bản CUDA của Kaggle) | In ra 2 GPU T4 và đúng phiên bản |
   | 2. Tự kiểm | `selfcheck --live`: ghi highway-v0 trên chính máy Kaggle rồi chạy lại trên GPU. Không `--live`: chạy lại bản ghi của laptop | `--live` FAIL thì ô này dừng notebook (kể cả khi Save & Run All), không train. Xem mục "Nếu tự kiểm báo FAIL" |
   | 3. Đo tốc độ | Bao nhiêu bước mỗi giây với 8, 32, 73 run | Chỉ chạy ở phiên đầu (`FIRST_SESSION = True`) |
   | 4. Train | Ba tiến trình song song: DDQN 73 run trên GPU 0; PPO và nhóm E6 (3 run DDQN, OccupancyGrid) trên GPU 1; dừng 11 giờ sau khi phiên bắt đầu (tính cả các ô trước); rồi gói `results` vào `results.tar` | `exit code 0` cho cả ba (`ddqn`, `ppo`, `ddqn_e6`). Khác 0: xem mục "Nếu ô 4 báo exit code khác 0" |
   | 5. Tình trạng | Đuôi log và số run đã xong trong `results.tar` | |

4. Để train chạy không cần mở trình duyệt: **Save Version → Save & Run All (Commit)**. Kaggle chạy toàn bộ
   notebook trong nền tối đa 12 giờ và lưu `/kaggle/working` làm output của version đó.
5. Phiên sau: thêm output của version vừa xong làm input (bước 2) rồi lại **Save & Run All**. Ô đầu tự chép
   `results.tar` của phiên trước vào output, trước mọi ô có thể lỗi, nên output của một phiên lỗi giữa chừng vẫn
   mang `results.tar` và dùng làm input cho phiên sau được. Ô 4 giải nén nó, train tiếp từ checkpoint rồi gói lại.
   Lặp lại tới khi ô 5 báo đủ 149 run xong.
   Mỗi phiên chỉ để **một** output làm input (của version gần nhất): gỡ input của version cũ hơn, nếu không ô đầu
   báo lỗi "nhiều results.tar" trước khi chép gì; khi đó gỡ input thừa rồi chạy lại, và đừng dùng output của lần
   lỗi đó làm input.
   Chạy tay từng ô mà lỡ gắn nhầm output cũ: đổi input sang version gần nhất rồi chạy lại ô đầu, ô đầu chép lại
   `results.tar` đúng. Nếu ô 4 đã giải nén bản cũ, ô đầu dừng và chỉ cách: xoá thư mục `/kaggle/working/results`
   rồi chạy lại ô đầu. Nếu ô 4 đã train xong và gói lại từ bản cũ, `results.tar` lúc này là của phiên, nên ô đầu
   giữ nó và không báo gì: muốn train lại từ input đúng thì xoá `/kaggle/working/results.tar` rồi chạy lại ô đầu.

Hạn mức GPU của Kaggle tính theo giờ mỗi tuần (xem ở trang Settings của tài khoản); một phiên 2×T4 dùng hết hạn
mức nhanh như một phiên 1 GPU.

## Ghi chú về cách chạy

- Ba nhóm, mỗi nhóm một tiến trình: 73 run DDQN trên cuda:0; 73 run PPO và 3 run DDQN với OccupancyGrid (E6)
  trên cuda:1. Trên T4, mỗi bước của một nhóm tốn khoảng 370 ms cố định dù nhóm lớn hay nhỏ (phiên đầu đo được:
  8 run 405 ms, 73 run 658 ms), nên nhóm 3 run của E6 cần khoảng 22 giờ. Nếu đứng sau nhóm 73 run trên cuda:0, nó chỉ
  bắt đầu ở phiên 4 và kéo việc train tới phiên 6; vì vậy nó có tiến trình riêng (lần chạy đầu: từ phiên 2).
  Một nhóm chỉ train tiếp trên GPU mà nó bắt đầu: E6 phải luôn ở cuda:1, và ô 4 lọc E6 khỏi tiến trình DDQN trên
  cuda:0. Nếu ô 4 bị đổi lại thành hai tiến trình (DDQN nhận cả E6), tiến trình DDQN dừng ngay khi bắt đầu với lỗi
  "it ran on cuda:1 …; resume it there" (exit code 1), nên nhóm 73 run không được train trong phiên đó. Không mất
  gì, và đừng xoá file như lỗi gợi ý: đặt lại ô 4 như trong gói rồi chạy phiên sau.
  Mọi run của một nhóm tiến cùng nhau, nên các run trong nhóm xong cùng lúc. Muốn có P0 sớm như kế hoạch
  (E1_P0 trước), đổi `EXPS = ["E1_P0"]` ở ô 4 cho phiên đầu, rồi trước phiên thứ hai đặt lại
  `EXPS = ["E1", "E2", "E3b", "E4b", "E5", "E6"]`: notebook lưu thay đổi này qua các phiên và không tự kiểm, nên
  nếu quên, các phiên sau chỉ train 20 run E1_P0 rồi không train gì nữa.
- Checkpoint của mỗi nhóm nằm ở `results/full/hgpu_groups/`, được lưu ở mỗi mốc đường học, mỗi 30 phút và khi
  hết giờ. Checkpoint DDQN chứa replay buffer nên lớn: nhóm 73 run khoảng 0,9 GB, nhóm E6 khoảng 0,6 GB (mỗi quan
  sát OccupancyGrid có 484 số); nhóm PPO khoảng 0,15 GB. `results.tar` khoảng 1,7 GB.
- Output của notebook chỉ giữ `results.tar` cùng vài file nhỏ (log, bản ghi của self-check), không
  giữ thư mục `results`: Kaggle giới hạn số file của một output (khoảng 500 theo một số nguồn, Kaggle không ghi
  rõ), còn ma trận full ghi khoảng 900 file (6 file mỗi run × 149 run). Vì vậy chỉ phần đã train tới lúc ô 4 gói
  lại mới được giữ; một phiên bị Kaggle dừng trước đó không giữ tiến độ của nó, nhưng `results.tar` của phiên trước
  vẫn còn.
- Trainer chỉ train tiếp khi code, phiên bản thư viện, cấu hình và thiết bị giống lúc bắt đầu. Nếu khác, nó dừng
  và nói lý do; không xoá gì.
- TIMING không chạy ở đây: hai run đó đo tốc độ một run trên một CPU, chạy bằng `src.train` của m2_rl_project.

## Nếu ô 4 báo exit code khác 0

- Ô 4 vẫn gói `results.tar` nên không mất tiến độ, và notebook vẫn chạy hết, nên với Save & Run All version đó
  trông như chạy xong. Sau mỗi phiên, xem dòng `exit code` của ô 4 và đuôi `train_ddqn.log`, `train_ppo.log`,
  `train_ddqn_e6.log` mà ô 5 in ra.
- Lý do thường gặp: dataset code hoặc phiên bản thư viện khác lúc các nhóm bắt đầu, ví dụ đã tải lên một version
  mới của dataset `highway-gpu-code` giữa chừng. Giữ nguyên dataset code từ phiên đầu tới khi xong.
- Đừng làm theo gợi ý xoá file `hgpu_groups/...` trong log: sau ô 4, các file đó chỉ còn trong `results.tar`, và
  xoá chúng là train lại cả nhóm từ đầu. Gửi tôi đuôi log mà ô 5 in ra.

## Nếu tự kiểm báo FAIL

- `--live` FAIL: môi trường GPU không còn giống highway-v0 trên máy đó. Ô 2 dừng notebook nên không có gì được
  train (`results.tar` của phiên trước vẫn có trong output); gửi tôi toàn bộ dòng in ra.
- Chỉ bản không `--live` FAIL (còn `--live` PASS): đây là điều dự kiến trên Kaggle. highway-v0 trên Linux tự nó cho
  số khác laptop ở chữ số cuối (thư viện toán C của Linux làm tròn một số giá trị sin, tan, lũy thừa khác Windows).
  Train vẫn đúng highway-v0 trên máy đó, nhưng các run không lặp lại từng bit kết quả của laptop; `src.train` chạy
  trên Linux cũng vậy. Khi đưa kết quả về, ghi điều này vào design_log.
- Python của Kaggle < 3.12: `sum()` của Python cộng khác (không bù sai số); code đã theo đúng trình thông dịch
  đang chạy, `--live` vẫn phải PASS.

## Khi xong: đưa kết quả về m2_rl_project

1. Ở trang notebook, tab **Output** của version cuối → tải `results.tar`, rồi giải nén: `tar -xf results.tar`
   (Git Bash) cho thư mục `results/`.
2. Chép `results/full/runs/<run_id>/` vào `m2_rl_project/results/full/runs/`. Không chép `hgpu_groups/`
   (checkpoint của các nhóm; khi mọi nhóm đã xong, thư mục này rỗng).
3. Ở m2_rl_project, `scripts.run_matrix --scale full --exp ... --dry-run` phải báo các run đó là `done`
   (config.json khớp cấu hình). Rồi đánh giá và vẽ hình như kế hoạch (`scripts.evaluate_matrix`, `make_figures`).
   `config.json` của mỗi run có mục `trainer` ghi `hgpu`, thiết bị, chế độ và nhóm; `git_commit` là commit của
   highway_gpu.
4. Hai run TIMING train bằng `src.train` của m2_rl_project nên mang commit của m2_rl_project. Vì vậy
   `make_figures` luôn in "WARNING: results come from more than one code version" và `MANIFEST.json` ghi hai
   commit train: đây là điều dự kiến, không phải lỗi. Ghi điều này vào design_log; cảnh báo chỉ đáng lo khi có
   commit thứ ba.
