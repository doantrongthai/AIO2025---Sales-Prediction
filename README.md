# Dự Đoán Giá Nhà

Dự án machine learning dự đoán giá nhà sử dụng các kỹ thuật hồi quy nâng cao với đánh giá mô hình toàn diện và phân tích SHAP (AIO2025).

## Cấu Trúc Dự Án

```
house-price-prediction/
├── config.py                 # Cấu hình và siêu tham số
├── utils.py                  # Các hàm tiện ích và load dữ liệu
├── preprocessing.py          # Xử lý đặc trưng và tiền xử lý
├── models.py                 # Định nghĩa và đánh giá mô hình
├── visualization.py          # Công cụ trực quan hóa
├── main.py                   # Chạy pipeline chính
├── shap_analysis.py          # Phân tích SHAP và đánh giá bootstrap
├── requirements.txt          # Thư viện Python cần thiết
├── data/
│   └── train-house-prices-advanced-regression-techniques.csv
└── README.md
```

## Yêu Cầu

- **Python 3.10 - 3.13** (Khuyến nghị: Python 3.13)
- **QUAN TRỌNG:** Không dùng Python 3.14+ vì thư viện SHAP chưa hỗ trợ

## Cài Đặt

### 1. Kiểm tra phiên bản Python

```bash
python --version
```

**Phải từ 3.10 đến 3.13 (khuyến nghị 3.13). Nếu Python 3.14+, cài lại Python 3.13.**

### 2. Tạo môi trường ảo

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Nếu có nhiều phiên bản Python, chỉ định Python 3.13:**
```bash
py -3.13 -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Nếu có nhiều phiên bản Python:**
```bash
python3.13 -m venv venv
source venv/bin/activate
```

### 3. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

## Sử Dụng

### Chạy Pipeline Chính

```bash
python main.py
```

Thực hiện:
- Đánh giá các mô hình cơ bản
- Thử nghiệm đặc trưng đa thức
- Tinh chỉnh siêu tham số ElasticNet
- So sánh các mô hình robust

### Chạy Phân Tích SHAP

```bash
python shap_analysis.py
```

Thực hiện:
- Cross-validation với bootstrapping
- Ước lượng khoảng tin cậy
- Tạo biểu đồ SHAP summary

## Kết Quả Thực Nghiệm

### So Sánh Hiệu Suất Mô Hình

| Thí Nghiệm | Mô Hình Tốt Nhất | RMSE | R² | Nhận Xét |
|------------|------------------|------|-----|----------|
| Mô hình cơ bản | Ridge | $25,349 | 0.908 | Ridge với điều chuẩn L2 vượt trội hơn hồi quy tuyến tính và Lasso bị thiếu khớp |
| Đặc trưng đa thức | Bậc 1 | N/A | 0.876 | Đặc trưng tuyến tính cho R² cao nhất, bậc 2-3 gây quá khớp nghiêm trọng |
| ElasticNet điều chỉnh | Lasso thuần | N/A | 0.884 | Grid search tìm alpha=0.003, l1_ratio=1.0, cải thiện đáng kể so với mặc định |
| Mô hình bền vững | **Hồi quy phân vị** | **$23,425** | **0.922** | Kết quả cao nhất nhờ dự đoán trung vị, xử lý ngoại lệ hiệu quả |


## Tính Năng

### Tiền Xử Lý
- KNN imputation cho giá trị thiếu
- IQR clipping cho outliers
- Standard scaling
- Ordinal & One-hot encoding
- Polynomial features

### Mô Hình
- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet (hyperparameter tuning)
- Robust models (Huber, Quantile, RANSAC)

### Đánh Giá
- K-Fold cross-validation
- Bootstrap confidence intervals
- RMSE, MAE, R² metrics
- SHAP interpretability

## Cấu Hình

Chỉnh sửa `config.py` để thay đổi tham số:

```python
VARIANCE_THRESHOLD = 0
POLYNOMIAL_DEGREES = [1, 2, 3]
ELASTIC_NET_PARAMS = {
    'alphas': np.logspace(-4, 3, 20),
    'l1_ratios': np.linspace(0, 1, 10)
}
CV_SPLITS = 5
N_BOOTSTRAPS = 1000
```
