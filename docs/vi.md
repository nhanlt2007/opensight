# OpenSight 0.18.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.18.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.18.0

Dùng `--junction` cho camera cố định để kiểm tra va chạm ngang và ghép lại hai xe có khung hình chồng lấn. Ở vòng xoay, bộ lọc đòi hỏi thêm bằng chứng hai xe áp sát trước khi phát cảnh báo. Chế độ mặc định và API Rust giữ nguyên.

```sh
opensight guard --source traffic.mp4 --junction --fast --jsonl runs/junction.jsonl
python -m benchmarks.real.junction_audit
```

| Chỉ số | Selective 0.17 | Junction 0.18 |
|---|---:|---:|
| Đoạn đối chứng Carmel mới bị cảnh báo | 32/72 | 2/72 |
| Vụ va chạm ngang mới được định vị trước va chạm | 2/24 | 3/24 |
| Đúng cả cặp xe và vị trí trên các vụ mới có đánh dấu | 2/14 | 2/14 |
| Đoạn mở đầu đối chứng bị cảnh báo | 0/80 | 0/80 |
| Định vị va chạm ngang trên bộ cũ | 8/32 | 15/32 |
| Đúng cặp xe và vị trí va chạm ngang trên bộ cũ | 7/24 | 11/24 |
| Cảnh báo sớm trên bộ vòng xoay đã dùng để phát triển | 33/51 | 4/51 |
| Video TAD bình thường bị cảnh báo | 6/127 | 6/127 |
| Đúng cặp xe đâm sau trên HWID12 | 4/9 | 4/9 |

**Chưa đạt đồng thời mục tiêu recall và báo sai.** Hai cảnh báo trên 72 đoạn Carmel tương ứng 1/24 ở Monon, 1/24 ở Rangeline và 116th, 0/24 ở Rangeline và Medical. Bộ Carmel cũ vẫn vượt 5% với 4/72 đoạn bị cảnh báo. Các đoạn mới nằm ở địa điểm đã biết. Chưa đủ bằng chứng để đảm bảo dưới 5% cho camera khác.

Một cảnh báo sớm phải nằm trong 1,5 giây trước sự kiện. Chỉ 5/24 vụ va chạm ngang mới có đủ 1,5 giây hình ảnh trước va chạm. Có 13 vụ không tạo được cặp xe đề xuất trong cửa sổ này. Mốc đánh dấu cặp xe do trợ lý ước lượng từ hình ảnh, chưa có người đánh giá độc lập. Trên video vòng xoay, nếu gộp cả ứng viên trong `junction_candidate` thì có 33/51 sự kiện trùng thời điểm. Chỉ 4/51 có cảnh báo thật trong `alerts`.

Trên Apple M5 Pro, `--junction --fast` đạt 80.53477737631735 FPS gộp trên 11.558 khung hình từ giải mã đến tạo báo cáo. Có 23/51 video vượt 60 FPS. Phép đo loại trừ dựng hình và ghi tệp. Chỉ dùng `--fast` với tệp cục bộ, chiều rộng tối đa 1280 pixel.

**Chỉ dùng cho nghiên cứu.** Không dựa vào kết quả để quyết định lái xe.

[Chi tiết từng video](../benchmarks/real/v18) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
