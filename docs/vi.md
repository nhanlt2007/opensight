# OpenSight 0.13.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.13.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.13.0

Ở vòng xoay, hệ thống yêu cầu cùng cặp xe có tín hiệu nguy cơ cao hai lần trong 0,28 giây. Dùng `--roundabout` khi biết chắc vị trí đặt camera, hoặc `--v12` để đối chiếu bản cũ.

**Ít cảnh báo sai hơn nhưng bỏ sót nhiều sự cố hơn.** Bộ 66 video vòng xoay bình thường đã được dùng để huấn luyện hoặc phân tích lỗi. Trên 32 video sự cố khác được giữ riêng sau lần sửa cuối, số video được cảnh báo trong 1,5 giây trước lúc sự cố bắt đầu giảm từ 15 xuống 3.

| Chỉ số trên cùng video | v0.12 | v0.13 |
|---|---:|---:|
| Video vòng xoay bình thường có báo động | 44/66 | 1/66 |
| Video vòng xoay có cảnh báo quanh sự cố, tính cả lúc đang xảy ra | 21/32 | 6/32 |
| Đúng vùng va chạm ngang trong 1,5 giây cuối | 23/32 | 23/32 |
| Đúng cặp xe và vị trí trên nhóm va chạm ngang có đánh dấu | 11/24 | 11/24 |
| Đúng vị trí đâm sau trên tập bổ sung | 4/9 | 4/9 |
| Đúng cặp xe và vị trí đâm sau trên nhóm có đánh dấu | 3/7 | 3/7 |

Các video đâm sau có thể trùng nguồn quay với dữ liệu cũ. Điểm đánh dấu do AI đọc từ ảnh và chưa được người độc lập xác minh. Nhãn vòng xoay chỉ ghi khoảng thời gian sự cố. Chưa thể kết luận tỷ lệ báo sai dưới 5% trên camera mới hoặc recall trên 60% cho mọi loại va chạm.

Trên Apple M5 Pro, tốc độ gộp gồm giải mã và tính kết quả là 65.77577396214365 FPS trên 32 video va chạm ngang và 90.26162382318186 FPS trên bảy video vòng xoay. Các số này chưa tính dựng hình.

**Chỉ dùng cho nghiên cứu.** Không dựa vào kết quả để quyết định lái xe.

```sh
python -m benchmarks.real.junction_report
```

[Chi tiết từng video](../benchmarks/real/v13) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
