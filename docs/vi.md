# OpenSight tiếng Việt

[Trở về trang chính](../README.md) · [Số đo thực nghiệm](../benchmarks/RESULTS.md) · [Hiệu chuẩn camera](calibration.md)

Cài Python 3.12 hoặc 3.13, Rust stable và trình liên kết trên máy. Trong môi trường Python riêng, chạy lần lượt các lệnh sau.

```sh
git clone https://github.com/nhanlt2007/opensight.git
cd opensight
python -m pip install -e ".[video,vision,train,test,evaluation]"
python examples/demo_video.py
```

Lần đầu cần mạng để tải đoạn phim thật và trọng số. Kết quả gồm `output_demo.mp4` và `assets/demo_preview.gif`. Khung trái hiển thị xe cùng mã theo dõi. Khung phải hiển thị dự báo hai giây. Màu xanh dương báo xe mới xuất hiện. Màu vàng báo vùng bất định giao nhau cùng thời điểm. Màu đỏ nhấp nháy khi cặp xe đó còn có thời gian chạm dự kiến dưới 1,5 giây.

```sh
python examples/demo_video.py --input traffic.mp4 --query car --query motorbike --query pedestrian --output street.mp4 --gif street.gif
python train/train_ssl.py ./videos --steps 2000 --batch 16 --out runs/temporal.pt
```

Với camera riêng, hãy dùng bản hiệu chuẩn riêng. Khi chưa đủ dữ liệu, phần mềm chỉ vẽ đường tâm. Bản mẫu có 97/105 quỹ đạo nằm trọn trong vùng dự báo. Mức 92,38% còn thấp hơn mục tiêu 95%. Tốc độ phát phim khác tốc độ tính toán thực tế. Đây là dự án nghiên cứu, không dùng để điều khiển xe.
