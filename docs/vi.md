# OpenSight 0.10.0

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.10.0 https://github.com/nhanlt2007/opensight.git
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

## Kết quả v0.10.0

Bản mới [đối chiếu chuyển động với tối đa tám cặp xe](encounter.md). Nếu hai cặp có điểm quá sát nhau, hệ thống có thể chỉ báo vị trí và để trống mã xe. Ngưỡng cảnh báo thay đổi theo chuyển động nền và góc nhìn ước lượng. Thêm `--v09` vào lệnh `opensight guard` để chạy lại bản cũ.

| Bộ kiểm tra cuối | v0.9 | v0.10 |
|---|---:|---:|
| Đúng vị trí trong 1,5 giây trước va chạm | 28/64 | 35/64 |
| Đúng vị trí và sớm ít nhất 0,5 giây trong khoảng đó | 19/64 | 23/64 |
| Đúng cả hai xe và vị trí trên nhóm có đánh dấu | 4/18 | 4/18 |
| Video bình thường có báo sai | 3/99 | 3/99 |
| Góc cao | 0/22 | 3/22 |
| Đường phố và góc khác | 3/71 | 0/71 |
| Thiếu sáng | 0/6 | 0/6 |

Bộ kiểm tra có 56 vụ đâm ngang và 8 vụ va quệt bên hông. Các tệp không trùng tập huấn luyện hay đợt thử trước, nhưng địa điểm quay có thể lặp. Chỉ 7/18 vụ có đủ hai khung xe khớp với tâm xe đã đánh dấu ở thời điểm kiểm tra. Dấu tâm do AI gán trên một khung hình, chưa có người kiểm tra độc lập. Bản mới loại một cặp sai nhưng chưa nhận diện thêm cặp đúng.

Khi chạy lại 16 vụ đâm sau cũ, số vụ đúng vị trí tăng từ 1 lên 2. Số vụ đúng cả hai xe và vị trí tăng từ 0 lên 1 trong 10 vụ có nhãn cặp. Kết quả này được tính riêng. Chế độ `review` tìm đúng vị trí ở 50/64 vụ mới nhưng báo cả 99 video bình thường.

CPU Apple M5 Pro đạt 72.8981176909681 FPS trên tổng số 4.533 khung hình trước va chạm, gồm giải mã và xử lý, chưa vẽ radar. Có 51/64 video vượt 60 FPS. Trung vị ba lần xuất MP4 có radar từ một video 720p khác đạt 80.59155494679759 FPS.

**Chỉ dùng cho nghiên cứu.** Recall đạt 54,6875%. Tỷ lệ báo sai ở góc cao vượt 5%. Không dựa vào cảnh báo để quyết định lái xe.

```sh
python -m benchmarks.real.encounter_report
```

[Kiểm tra cặp xe](../benchmarks/real/v10/final/v10/audit.csv) · [Số liệu và phương pháp](../benchmarks/RESULTS.md)
