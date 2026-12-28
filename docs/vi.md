# OpenSight 0.5.1

[Trang chính](../README.md) · [Số đo](../benchmarks/RESULTS.md) · [Guard](guard.md)

Trong môi trường ảo Python 3.12 hoặc 3.13 có Rust stable, chạy lần lượt các lệnh sau.

```sh
git clone --branch v0.5.1 https://github.com/nhanlt2007/opensight.git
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

## Kết quả trên camera cố định

| Chế độ | Phát hiện đúng trong 1,5 giây trước va chạm | Clip bình thường có báo động giả |
|---|---:|---:|
| v0.5.0 guarded | 23/112 | 23/66 |
| v0.5.1 guarded mặc định | 21/112 | 3/66 |
| v0.5.1 giữ quy tắc mới và bỏ bằng chứng cặp xe | 18/112 | 3/66 |
| review ở cả hai phiên bản | 85/112 | 64/66 |

Một lần cảnh báo trong khung va chạm có nhãn với thời gian báo trước lớn hơn 0 và không quá 1,5 giây là đủ tính một ca đúng. Chỉ cần một cảnh báo va chạm trên toàn bộ clip bình thường là tính một ca báo sai. Các clip đã được xem khi tinh chỉnh ngưỡng. Chưa có kiểm chứng độc lập trên camera mới.

Rust chấm điểm theo vận tốc áp sát, góc chuyển động và giao nhau của hai vùng bất định tại cùng thời điểm từ 0,5 tới 1,5 giây. Khi thiếu mặt đường, hệ thống vẫn có thể cảnh báo dựa trên chuyển động ảnh. Cảnh báo chỉ dựa vào ảnh không có TTC hay ID của cặp xe.

```sh
opensight guard --source traffic.mp4 --social-config examples/social.json --jsonl social.jsonl
opensight guard --source traffic.mp4 --no-social --jsonl legacy.jsonl
python -m benchmarks.real.compare_social benchmarks/real/social/before benchmarks/real/social/after
```

Tùy chọn `--no-social` khôi phục quy tắc cảnh báo v0.5.0. GIF dùng `review` để minh họa ứng viên cần người xem xét. Không coi cảnh báo đó là bằng chứng đã có tai nạn.

**Không dùng kết quả để điều khiển xe.** Chưa có cấu hình nào đồng thời đạt recall trên 60% và tỷ lệ clip báo sai không quá 5%. Che khuất, mưa, sương mù, góc máy và sai số ước lượng mặt đường có thể làm sai kết quả. Xem [phương pháp đo](../benchmarks/RESULTS.md) và [kế hoạch tiếp theo](../README.md#roadmap).
