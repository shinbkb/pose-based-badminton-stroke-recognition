# Nhận dạng kỹ thuật cầu lông từ tư thế người chơi

Dự án nghiên cứu cách biểu diễn động tác cầu lông bằng chuỗi khớp cơ thể thay vì dùng trực tiếp toàn bộ ảnh video. Mã nguồn gồm phần chuẩn bị dữ liệu, trích xuất tư thế 2D bằng YOLO26 Pose, nâng tư thế lên 3D bằng MotionBERT và các thí nghiệm phân loại với ST-GCN.

**Phạm vi hiện tại:** pipeline đang sử dụng tạo ra chuỗi khớp 3D theo thời gian. Mã huấn luyện và đánh giá ST-GCN được giữ lại để tham khảo các thí nghiệm phân loại trước đây; hiện chưa có một lệnh duy nhất chạy trọn quy trình từ video đến nhãn kỹ thuật. Vì vậy, các tệp pose 3D không nên được hiểu là kết quả nhận dạng cuối cùng.

## Dữ liệu và luồng xử lý

Dữ liệu đầu vào là video động tác cầu lông được tổ chức theo lớp trong thư mục data/VideoBadminton_Dataset. Bước tiền xử lý kiểm tra video, tạo danh sách mẫu và chia tập train, val, test theo nhóm nguồn video để hạn chế các clip cùng nguồn xuất hiện ở nhiều tập.

| Bước | Đầu vào | Đầu ra chính |
| --- | --- | --- |
| Tiền xử lý | Video trong data/VideoBadminton_Dataset | Manifest trong processed/manifests/; dữ liệu RTMPose của thí nghiệm cũ trong processed/joints_npy_balanced/ |
| YOLO26 Pose | Video và manifest | Tọa độ 17 khớp 2D và điểm tin cậy của tối đa hai người chơi trong processed/joints_npy_yolo26s_pose/ và processed/scores_npy_yolo26s_pose/ |
| MotionBERT | Tọa độ và điểm tin cậy 2D từ YOLO | Chuỗi 17 khớp 3D theo chuẩn H36M và điểm tin cậy trong processed/joints_3d_motionbert/ và processed/scores_h36m_motionbert/ |
| ST-GCN (thí nghiệm trước đây) | Chuỗi khớp 2D hoặc 3D | Checkpoint, bảng đánh giá và biểu đồ của từng lần chạy |

Các tệp pose được lưu theo tập dữ liệu và lớp. Một mẫu có nhiều khung hình; mỗi khung hình chứa tối đa hai người chơi và 17 khớp. Kết quả 2D có hai tọa độ x, y cho mỗi khớp; kết quả 3D có ba tọa độ. Điểm tin cậy được lưu riêng.

## Cấu trúc thư mục

~~~text
.
├── data/                    Video gốc; không theo dõi bằng Git
├── processed/               Manifest, pose, điểm tin cậy và kết quả xử lý
├── models/                  Trọng số YOLO đầu vào
├── third_party/MotionBERT/  Mã và cấu hình MotionBERT
├── notebooks/               Notebook gốc của các workflow và thí nghiệm
├── scripts/                 Script xuất từ notebook để xử lý dữ liệu
├── experiments/             Script huấn luyện và đánh giá ST-GCN
│   └── runs/                Đầu ra của các lần huấn luyện mới
├── src/badminton_stroke/    Dataset, đường dẫn và mô hình dùng chung
├── tools/                   Công cụ xuất và kiểm tra script từ notebook
├── tests/                   Kiểm tra cấu trúc và mô hình
├── docs/                    Quy ước tổ chức dự án
├── pyproject.toml           Phụ thuộc Python
└── uv.lock                  Phiên bản phụ thuộc đã khóa
~~~

File dataset.py ở thư mục gốc chỉ giữ tương thích với mã cũ. Phần triển khai được dùng chung nằm trong src/badminton_stroke/. Những script trong scripts/ và experiments/ được sinh từ notebook; nếu sửa workflow, hãy sửa notebook tương ứng rồi xuất lại script.

## Chuẩn bị môi trường

Dự án khai báo Python 3.11–3.12 và các gói phụ thuộc trong pyproject.toml, uv.lock. Chạy từ thư mục gốc của repository:

~~~bash
uv sync --frozen
source .venv/bin/activate
~~~

Trước khi chạy, cần có:

- Bộ video trong data/VideoBadminton_Dataset hoặc tệp data.zip hợp lệ ở thư mục gốc.
- Trọng số YOLO tại models/yolo26s-pose.pt.
- Mã nguồn MotionBERT tại third_party/MotionBERT/ và cấu hình configs/pose3d/MB_ft_h36m_global_lite.yaml.
- Checkpoint MotionBERT tại third_party/MotionBERT/checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/. Checkpoint này không có sẵn trong thư mục dự án hiện tại.

Lưu ý: mục third_party/MotionBERT đang được Git ghi như một submodule, nhưng repository hiện chưa có tệp .gitmodules. Khi clone trên máy khác, cần tự chuẩn bị thư mục MotionBERT cho đến khi cấu hình submodule được hoàn thiện.

## Chạy pipeline tạo pose

~~~bash
python scripts/preprocess_data.py --non-interactive
python scripts/extract_yolo_pose.py --non-interactive
python scripts/extract_motionbert_3d.py --non-interactive
~~~

**Bước 1 — tiền xử lý.** Script tạo manifest và thực hiện cả phần RTMPose kế thừa từ notebook gốc. Hiện script vẫn kiểm tra data.zip trước khi dùng dữ liệu đã giải nén. Nếu chỉ có thư mục video mà không có data.zip, script sẽ yêu cầu điền GOOGLE_DRIVE_DATA_URL trong notebooks/data-preprocessing.ipynb và xuất lại script. Đây là giới hạn của workflow hiện tại.

**Bước 2 — YOLO26 Pose.** Script đọc video theo manifest, tìm tối đa hai người trong mỗi khung hình và lưu tọa độ 2D cùng điểm tin cậy. Cần có trọng số YOLO ở đường dẫn nêu trên.

**Bước 3 — MotionBERT.** Script đọc đầu ra YOLO, chuyển thứ tự khớp sang H36M và dự đoán tư thế 3D. Cần có mã, cấu hình và checkpoint MotionBERT trước khi chạy. Nếu thiếu một trong các thành phần đó, script sẽ dừng và báo đường dẫn cần bổ sung.

Tùy chọn --non-interactive dùng backend vẽ biểu đồ không cần cửa sổ đồ họa. Các script giữ cả bước thử mẫu, trực quan hóa và xử lý toàn bộ dữ liệu như notebook, nên thời gian chạy và tài nguyên cần thiết có thể lớn. Dùng --help để xem cách gọi mà không chạy workflow.

## Thí nghiệm phân loại ST-GCN

Ba script trong experiments/ lưu các thí nghiệm trước đây:

- train_stgcn.py: phân loại từ pose 2D.
- train_stgcn_motionbert.py: phân loại từ pose 3D do MotionBERT tạo ra.
- run_stgcn_ablation.py: so sánh các cách tạo đặc trưng đầu vào.

Chúng không cần chạy để tạo pose 3D. Cấu hình như số epoch, batch size và tên thí nghiệm hiện nằm trong notebook/script tương ứng; đầu ra của lần chạy mới được ghi vào experiments/runs/. Trước khi so sánh kết quả phân loại, cần kiểm tra số mẫu và số lớp trong từng tập dữ liệu: manifest hiện có 18 lớp ở train và val nhưng 17 lớp ở test.

## Kiểm tra và phát triển

~~~bash
python tools/export_notebooks.py --check
python -m unittest discover -s tests -v
~~~

Nếu thay đổi notebook, chạy python tools/export_notebooks.py để tạo lại script rồi kiểm tra bằng --check. Để dùng trực tiếp package từ source tree khi chưa cài đặt nó:

~~~bash
PYTHONPATH=src python -c 'from badminton_stroke.models.stgcn import STGCNV2'
~~~

Xem thêm docs/project_structure.md để biết quy ước về đường dẫn và đầu ra. Thư mục report/, reports/ và các tệp ZIP là tài liệu đóng gói cục bộ, được bỏ qua khi thêm tệp mới vào Git.
