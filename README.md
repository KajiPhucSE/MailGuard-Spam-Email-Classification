# Phân loại email HAM/SPAM

Project là một ứng dụng Flask phân loại nội dung email bằng hai mô hình học máy:

- **Logistic Regression** là mô hình chính và quyết định nhãn HAM/SPAM của ứng dụng.
- **Multinomial Naive Bayes** là mô hình đối chứng, dùng để so sánh mức độ đồng thuận với mô hình chính.

Hai mô hình dùng chung đặc trưng **Word TF-IDF** với unigram/bigram và tối đa
100.000 đặc trưng. Kết quả của hai mô hình được hiển thị riêng; ứng dụng không
cộng hoặc trung bình hai xác suất.

## Chạy website

```powershell
python -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\Activate.ps1
python app.py
```

Sau đó mở <http://127.0.0.1:5000>.

Ứng dụng tải trực tiếp ba file đã huấn luyện ở thư mục gốc:

- `tfidf_vectorizer.pkl`
- `logistic_spam_model.pkl`
- `naive_bayes_spam_model.pkl`

Nếu thiếu hoặc không tương thích một trong ba file, website sẽ dừng dự đoán và
hiển thị trạng thái model chưa sẵn sàng.

## Luồng dự đoán

1. Nhận nội dung email từ giao diện.
2. Phân tích email thô và tiền xử lý bằng `src/preprocessing.py`.
3. Biến đổi văn bản bằng TF-IDF đã lưu.
4. Logistic Regression đưa ra **kết luận chính**.
5. Naive Bayes đưa ra **kết quả đối chứng** độc lập.

API `POST /predict` trả về:

```json
{
  "cleaned_text": "...",
  "logistic_regression": {"label": "HAM", "probability": 0.08},
  "naive_bayes": {"label": "HAM", "probability": 0.03}
}
```

`probability` là xác suất email thuộc lớp SPAM.

## Các file chính

- `app.py`: tải model, kiểm tra request và cung cấp route Flask.
- `src/inference.py`: kiểm tra tính tương thích của TF-IDF/LR/NB và thực hiện dự đoán.
- `src/preprocessing.py`: tiền xử lý dùng khi dự đoán.
- `src/email_parser.py`: đọc cấu trúc RFC/MIME của email thô.
- `templates/index.html`: cấu trúc giao diện.
- `static/css/app.css`: thiết kế responsive và trạng thái kết quả.
- `static/js/app.js`: tương tác, gửi request và hiển thị LR/NB.
- `email_origin.csv`: dữ liệu email gốc của project.

`spam_training.ipynb` là notebook huấn luyện chính, gọi đúng
`scripts/train_lr_nb.py`. Pipeline dùng TREC07 cùng Enron, Apache SpamAssassin và
Ling-Spam làm dữ liệu phát triển đa nguồn; các nguồn được chống trùng lặp, chia
theo nhóm/thread và cân bằng theo nguồn × nhãn. TREC07 test được giữ riêng và
TREC06 không được dùng trong huấn luyện này.

Notebook mặc định chạy **report-only** (`PUBLISH_MODELS=False`). Ba file model
website chỉ được thay khi người dùng chủ động bật publish và tất cả cổng sau đều
đạt: chất lượng test môn học, an toàn validation theo từng nguồn/risk slice,
kiểm tra sau refit và bộ email hành vi HAM/SPAM cố định. Nếu một cổng fail,
script vẫn ghi báo cáo nhưng không thay model website.

Kết quả report-only là kết quả thí nghiệm mới nhất, không mặc nhiên là số liệu của
ba model website. Chỉ coi báo cáo và website là cùng một phiên bản sau khi
`--publish` thành công. Các file trong `reports/` được sinh lại khi chạy notebook
và không bắt buộc để website dự đoán.

Có thể chạy cùng pipeline bằng Terminal:

```powershell
# Chỉ kiểm tra dữ liệu, split và model đang dùng
python scripts\train_lr_nb.py --check-only

# Huấn luyện + đánh giá, chỉ ghi report (khuyến nghị chạy trước)
python scripts\train_lr_nb.py

# Chỉ cập nhật website nếu toàn bộ publication gate đạt
python scripts\train_lr_nb.py --publish
```

Kết quả tái lập được lưu tại:

- `reports/spam_classifier_lr_nb_metrics.json`
- `reports/spam_classifier_lr_nb_comparison.csv`
- `artifacts/backups/lr_nb_*/` (bản sao model trước khi publish)

## Lưu ý cho báo cáo môn học

Chỉ dùng số liệu từ `spam_classifier_lr_nb_metrics.json` của lần chạy notebook
hiện tại. Trình bày Logistic Regression là mô hình chính, Multinomial Naive
Bayes là đối chứng; nêu rõ dữ liệu phát triển đa nguồn, cơ chế chống leakage,
cân bằng source × label, cấu hình thắng trên validation, kết quả TREC07 test và
trạng thái publication gate. Không gọi mô hình là “tối ưu tuyệt đối”; chỉ gọi là
cấu hình tốt nhất trong grid đã thử và phải ghi rõ nếu model chưa được publish.
