# OpenSight 0.16.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.16.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.16.0

Dùng `--advance` để chấm điểm từng cặp xe dựa trên chuyển động trước sự kiện và kiểm tra xe đang áp sát xe phía trước gần như đứng yên. Nếu còn đủ điểm ảnh bám theo xe bị che khuất một phần, hệ thống có thể giữ ID tối đa 0,5 giây. Chế độ mặc định vẫn giữ nguyên.

| Chỉ số | Temporal 0.15 | Advance 0.16 | Advance kèm roundabout |
|---|---:|---:|---:|
| Cảnh báo trong 1,5 giây trước khi sự kiện bắt đầu | 13/51 | 17/51 | 31/51 |
| Cảnh báo sớm đúng cặp xe tại vòng xoay | 2/19 | 4/19 | 6/19 |
| Video vòng xoay bình thường bị báo sai | 4/66 | 4/66 | 20/66 |
| Video TAD bình thường bị báo sai | 53/127 | 23/127 | Chưa đo |

**Chưa có cấu hình nào đạt đồng thời các mục tiêu.** Cả 51 video vòng xoay, gồm cả vụ suýt va chạm, đã dùng khi chọn ngưỡng. 66 video bình thường thuộc tập huấn luyện. Chỉ nên dùng `--advance --roundabout` để xem lại video vì tỷ lệ báo sai cao.

Trên nguồn cao tốc TAD mới, số video có cảnh báo giảm cả ở nhóm có nhãn tai nạn, từ 6/16 xuống 1/16. Một số video bắt đầu sau tai nạn nên không thể suy ra recall cảnh báo sớm từ nhãn này. Cặp xe đâm sau đúng trên HWID12 tăng từ 2/9 lên 3/9. Trên ACCIDENT, số ca đâm sau đúng cả vị trí và cặp xe giảm từ 3/7 xuống 1/7. Các điểm đánh dấu do AI đọc từ ảnh, chưa được người độc lập xác nhận.

Trên Apple M5 Pro, `--advance --fast` đạt 94.97541687264193 FPS gộp trên 11.558 khung hình, từ giải mã đến tạo báo cáo, chưa tính dựng hình hay ghi tệp. Có 31/51 video vượt 60 FPS. `--fast` chỉ dùng cho tệp cục bộ và giới hạn chiều rộng ở 1280 pixel.

```sh
opensight guard --source traffic.mp4 --advance --fast --jsonl runs/advance.jsonl
opensight guard --source traffic.mp4 --advance --confirm-pair --fast --jsonl runs/confirmed.jsonl
python -m benchmarks.real.advance_report
```

**Chỉ dùng cho nghiên cứu.** Không dựa vào kết quả để quyết định lái xe.

[Chi tiết từng video](../benchmarks/real/v16) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
