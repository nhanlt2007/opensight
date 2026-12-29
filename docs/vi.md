# OpenSight 0.12.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.12.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.12.0

Bản này [kiểm tra khoảng cách giữa hai xe qua nhiều khung hình](attribution.md). Khi một xe bị che, chương trình có thể gắn lại cặp ID đã quan sát trong tối đa 0,28 giây nếu cả hai xe vẫn có vị trí phù hợp. Dấu `~` chỉ xe được nối bằng chuyển động ảnh. Dùng `--v11` để đối chiếu phiên bản trước hoặc `--require-pair` để bỏ cảnh báo va chạm thiếu hai ID.

| Chỉ số trên cùng video | v0.11 | v0.12 |
|---|---:|---:|
| Đúng vùng va chạm trong 1,5 giây cuối | 50/85 | 51/85 |
| Đúng cặp xe có điểm cao nhất và đúng vị trí | 11/31 | 12/31 |
| Định vị vụ đâm sau | 3/14 | 3/14 |
| Đúng cặp xe và vị trí trong nhóm đâm sau đã đánh dấu | 2/11 | 2/11 |
| Định vị trên tập kiểm tra riêng chỉ gồm va chạm ngang | 26/32 | 27/32 |
| Đúng cặp và vị trí trên tập riêng có đánh dấu | 13/21 | 13/21 |

Tập 85 vụ đã được dùng khi sửa thứ tự ưu tiên. Tập 32 vụ được giữ riêng đến khi chốt mã. Các điểm đánh dấu do AI đọc từ ảnh, chưa được người độc lập kiểm tra. Đúng vị trí có thể chỉ là cảnh báo chuyển động không xác định được cặp xe. Bản mới bỏ sót cả 8 vụ đâm sau có dưới 1,5 giây hình ảnh trước va chạm.

**Chưa đạt mục tiêu báo sai dưới 5% ở mọi góc máy.** Trên hai bộ video bình thường đã dùng trước đây, 0/99 video HWID12 và 44/66 video vòng xoay có ít nhất một cảnh báo va chạm. Cảnh báo cũng xuất hiện ở 15/48 và 7/24 đoạn trước sự cố, nhưng các đoạn này có thể có nguy hiểm thật.

CPU Apple M5 Pro xử lý 6.505 khung hình ở 78,34264270361571 FPS và 91,24587421915204 FPS trong hai lượt, gồm giải mã và tính kết quả. Lượt đầu có 69/85 video vượt 60 FPS. Trên tập riêng, tốc độ gộp là 83,34785419287842 FPS.

**Chỉ dùng cho nghiên cứu.** Không dựa vào kết quả để quyết định lái xe.

```sh
python -m benchmarks.real.attribution_report
```

[Chi tiết từng video](../benchmarks/real/v12) · [Phương pháp và kết quả](../benchmarks/RESULTS.md)
