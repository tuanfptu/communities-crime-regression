# Communities and Crime Regression

Project Data Science hoàn chỉnh dự đoán chỉ số `ViolentCrimesPerPop` từ bộ dữ
liệu UCI Communities and Crime. Pipeline chỉ dùng NumPy và pandas, chạy hoàn
toàn cục bộ và giữ nguyên hai notebook bài tập ban đầu để đối chiếu.

## Pipeline

1. Đọc tự động 128 tên cột từ phần Weka trong `communities.names`.
2. Chuyển `?` thành missing value và loại identifier khỏi feature.
3. Chia dữ liệu xác định theo fold chính thức: fold 1–8 train, 9–10 test.
4. Điền missing bằng median của tập train, chuẩn hóa bằng thống kê tập train.
5. Huấn luyện Ridge Regression và giới hạn dự đoán về miền chuẩn hóa `[0, 1]`.
6. Báo cáo MAE, RMSE, R²; xuất dự đoán, model và hệ số feature.

## Chạy project

```powershell
python -m pip install -r requirements.txt
python src/crime_project.py
python -m unittest discover -s tests -v
```

Kết quả được tạo trong `artifacts/`:

- `metrics.json`: cấu hình split và các chỉ số đánh giá.
- `predictions.csv`: giá trị thật, dự đoán và sai số từng cộng đồng.
- `feature_importance.csv`: hệ số Ridge đã chuẩn hóa.
- `model.json`: toàn bộ tham số cần để tái lập phép dự đoán.

## Lưu ý sử dụng có trách nhiệm

Đây là dữ liệu tổng hợp từ Census 1990, FBI UCR 1995 và khảo sát lực lượng hành
pháp. Mô hình phù hợp cho mục đích học thuật, không phù hợp để ra quyết định về
cá nhân, phân bổ cảnh sát hay chính sách hình sự. Hệ số thể hiện **mối liên hệ**
trong dữ liệu lịch sử, không chứng minh quan hệ nhân quả.
