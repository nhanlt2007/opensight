# OpenSight 0.17.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.17.0 https://github.com/nhanlt2007/opensight.git
cd opensight
python -m pip install "maturin>=1.10,<2"
python -m pip install -e ".[realtime,vision,test,evaluation]" --no-build-isolation
python -m opensight.bev_3d
python -m opensight.realtime --world
python examples/demo_video.py --backend metric --policy review
opensight guard --source traffic.mp4 --record hud.mp4 --jsonl tracks.jsonl
```

Hai lệnh chuẩn bị tải trọng số và xuất ONNX trên máy. Demo ghi MP4 và GIF. Radar bên phải hiển thị vận tốc ước lượng, mốc khoảng cách và vùng bất định của một đối tượng được chọn. Vòng đỏ đánh dấu vị trí dự đoán có xung đột. Đoạn minh họa không có nhãn tai nạn.

Dùng `--source 0 --show` cho webcam, `--source env:CAMERA_URL` cho luồng RTSP đã được phép truy cập. Chế độ `--dashcam` chỉ ước lượng chuyển động tương đối với camera. Tùy chọn `--bell` phát tín hiệu chuông nếu terminal hỗ trợ. Cần khai báo hướng đi hợp lệ để kiểm tra đi ngược chiều. Không bật webhook ngoài hệ thống khi chưa xác định nơi nhận dữ liệu.

## Kết quả v0.17.0

Dùng `--selective` cho camera cố định để kiểm tra cặp xe áp sát, xe phía trước gần đứng yên và tình huống che khuất ngắn. Khi hai cặp xe có điểm gần bằng nhau và chung xe hoặc cùng vùng va chạm, bộ lọc có thể bỏ qua cả hai. Chế độ mặc định không thay đổi.

```sh
opensight guard --source traffic.mp4 --selective --fast --jsonl runs/selective.jsonl
python -m benchmarks.real.selective_report
```

| Chỉ số | Advance 0.16 | Selective 0.17 |
|---|---:|---:|
| Cảnh báo trong 1,5 giây trước sự kiện vòng xoay | 17/51 | 33/51 |
| Cảnh báo sớm đúng cặp xe vòng xoay | 4/19 | 5/19 |
| Video TAD bình thường bị báo sai | 23/127 | 6/127 |
| Đúng cặp xe đâm sau trên HWID12 | 3/9 | 4/9 |
| Đúng cặp và vị trí đâm sau trên ACCIDENT | 1/7 | 2/7 |
| Đúng cặp và vị trí va chạm ngang trên ACCIDENT | 11/24 | 7/24 |

**Chưa xác nhận được mức báo sai dưới 5% trên camera mới.** Các video vòng xoay và TAD trong bảng đã dùng để chọn ngưỡng. Vòng xoay có cả trường hợp suýt va chạm. Cảnh báo chỉ cần đến trước thời điểm bắt đầu sự kiện, kể cả khi chỉ sớm một phần giây. Có 15/51 vụ nhận cảnh báo sớm ít nhất một giây trong cửa sổ xét.

Trong 72 đoạn Carmel không có nhãn bất thường, số đoạn bị cảnh báo tăng từ 31 lên 35. Kết quả theo camera là 1/24 ở Monon, 15/24 ở Rangeline và 116th, 19/24 ở Rangeline và Medical. Hai vị trí Rangeline từng xuất hiện trong dữ liệu cũ. Tại Seattle, 1/275 video có cảnh báo. Dữ liệu Seattle chỉ có nhãn mật độ giao thông nên không thể suy ra tỷ lệ báo sai.

Trong 80 video bổ sung có nhãn tai nạn của TAD, số video có cảnh báo thay đổi từ 19 sang 15. Cả hai phiên bản chỉ khớp 1/7 cặp xe được đánh dấu trước khi chấm điểm. Các mốc đánh dấu bằng hình ảnh chưa được người độc lập xác nhận. Theo dõi qua che khuất trên UA-DETRAC chưa cải thiện.

Trên Apple M5 Pro, `--selective --fast` đạt 95.34012677677724 FPS gộp trên 11.558 khung hình từ giải mã đến tạo báo cáo, chưa tính dựng hình hay ghi tệp. Có 30/51 video vượt 60 FPS. Tùy chọn `--fast` chỉ dùng cho tệp cục bộ, giới hạn chiều rộng ở 1280 pixel.

**Chỉ dùng cho nghiên cứu.** Không dựa vào kết quả để quyết định lái xe.

[Chi tiết từng video](../benchmarks/real/v17) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
