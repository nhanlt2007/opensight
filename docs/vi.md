# OpenSight 0.7.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.7.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.7.0

Chế độ mặc định dùng Rust để tính thời điểm hai xe cùng chiều có thể chạm nhau khi một hoặc cả hai xe phanh. Khi một xe tạm mất dấu, hệ thống giữ thông tin cặp xe tối đa 0,2 giây và chỉ tính lại thời gian va chạm sau khi thấy cả hai xe. Các trường `braking_observations` và `rear_pairs` trong JSONL là dữ liệu chẩn đoán. Phanh gấp riêng lẻ không kích hoạt cảnh báo va chạm.

| Video kiểm tra cuối | Guarded v0.6 | Guarded v0.7 | Review |
|---|---:|---:|---:|
| Tai nạn phát hiện đúng | 8/64 | 8/64 | 42/64 |
| Trong đó, đâm từ phía sau | 1/32 | 1/32 | 19/32 |
| Video cao tốc góc cao báo sai | 4/44 | 1/44 | 44/44 |
| Đoạn đối chứng trước tai nạn có cảnh báo | 2/24 | 2/24 | 24/24 |

Mỗi vụ chỉ được tính một lần nếu có ít nhất một cảnh báo đúng vùng va chạm, sớm hơn thời điểm xảy ra tai nạn trên 0 và tối đa 1,5 giây. Cảnh báo va chạm bất kỳ trong video bình thường đều tính là báo sai. Đoạn đối chứng dài 6 giây trích từ các video khác, kết thúc ít nhất 3 giây trước tai nạn. Các đoạn này không có nhãn bình thường.

Trong 31 vụ đâm phía sau mà hệ thống bỏ sót, 9 vụ không có điểm dự báo trong vùng va chạm, 20 vụ thiếu cặp xe xác nhận cho điểm dự báo và 2 vụ còn lại không đủ bằng chứng. Đây là dấu hiệu quan sát được ở từng bước xử lý. Chưa có nhãn độc lập về lúc phanh, thời gian bị che khuất hay ID của xe liên quan.

CPU Apple M5 Pro đạt trung vị 92.49850585519694 FPS trong ba lần xử lý và xuất MP4 từ video kiểm tra 1280×720. Trong lần chạy trung vị, 61/166 khung hình mất hơn 16,67 ms.

```sh
opensight guard --source traffic.mp4 --jsonl guarded.jsonl
python -m benchmarks.real.rear_report
```

[Chi tiết 32 vụ](../benchmarks/real/v07/final/audit.csv) · [Số liệu và phương pháp](../benchmarks/RESULTS.md) · [Mô hình và quy tắc](longitudinal.md)

**Không dùng để điều khiển xe.** Recall chỉ đạt 12,5%. Tỷ lệ báo sai quan sát được dưới 5% trên 44 clip góc cao, nhưng một số góc camera cũng xuất hiện ở tập phát triển. Chưa thể khẳng định tỷ lệ này cho camera mới.
