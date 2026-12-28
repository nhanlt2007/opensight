# OpenSight 0.9.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.9.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.9.0

Bản mới phóng to vùng có xe nhỏ và dùng màu sắc, chuyển động để nối lại mã xe sau khi mất dấu tối đa 0,52 giây. Dùng `--legacy-pairs` để đối chiếu với v0.8. Khi chủ động bỏ 8 lần quan sát liên tiếp trên các xe đang được theo dõi ổn định, bản mới giữ đúng ID ở 150/151 trường hợp. Phép thử này chưa đo được mức che khuất thật.

| Phép đo | v0.8 | v0.9 |
|---|---:|---:|
| Xe cao dưới 32 pixel được ghép đúng | 990/2168 | 1149/2168 |
| Xe có ít nhất 20% diện tích khung chồng lên xe khác | 159/505 | 163/505 |
| Khung dự đoán không khớp nhãn | 2492 | 3358 |
| Cảnh báo đúng vị trí trước va chạm tối đa 1,5 giây | 11/48 | 9/48 |
| Riêng đâm từ phía sau | 1/16 | 1/16 |
| Cảnh báo đúng cả cặp xe và vị trí | 0/10 | 0/10 |

Trên bộ cuối, `guarded` bỏ sót 39 vụ. Chỉ 5/48 vụ có cảnh báo đúng trước ít nhất 0,5 giây. Các tâm xe do AI đánh dấu trên một khung hình chưa được kiểm chứng độc lập. Sáu vụ đâm sau khó xác định cặp vẫn nằm trong mẫu đo recall.

Cứ một cảnh báo va chạm trong video bình thường là tính một video báo sai. Kết quả là 3/63, gồm 3/44 ở nhóm đường phố, 0/16 ở góc cao và 0/3 ở nhóm thiếu sáng. `review` tìm đúng vị trí 32/48 vụ nhưng báo cả 63 video bình thường. Các tệp tách biệt, địa điểm quay có thể lặp lại.

CPU Apple M5 Pro đạt 67,30 FPS tính chung cho 2.701 khung hình trước va chạm, gồm giải mã và xử lý, chưa vẽ radar. Chỉ 31/48 clip vượt 60 FPS. Khi xuất MP4 có radar từ một video 720p riêng, trung vị ba lần chạy là 74,51 FPS.

**Chỉ dùng cho nghiên cứu.** Chưa đạt mục tiêu recall trên 60% và báo sai dưới 5% ở mọi góc camera. Không dựa vào cảnh báo để quyết định lái xe.

```sh
python -m benchmarks.real.visibility_report
```

[Kiểm tra 16 vụ đâm sau](../benchmarks/real/v09/check/v09/audit.csv) · [Số liệu và phương pháp](../benchmarks/RESULTS.md) · [Cách nhận diện và ghép xe](visibility.md)
