# Vai trò nhân quả ứng viên của các cột: Pima và Indian liver

**Trạng thái: đề xuất, chưa được chuyên gia lâm sàng xác nhận.** Các vai trò dưới đây dựa trên kiến thức y khoa phổ thông và phần mô tả dữ liệu, chưa được đối chiếu với tài liệu chuyên ngành. Không dùng làm kết quả chính.

Vai trò được xét so với nhãn bệnh Y:

- **Nguyên nhân:** có trước Y và có thể ảnh hưởng đến Y. CaRTO giữ nguyên các cột này.
- **Hệ quả:** chịu ảnh hưởng của Y. CaRTO biến đổi các cột này.
- **Chưa rõ:** có lý do hợp lý cho cả hai chiều. Các cột này được đặt ở vai trò khác nhau giữa các cấu trúc.

Các cấu trúc cụ thể nằm trong `causal_structures.py`. Chúng được cố định trước khi chạy, và mọi cấu trúc đều được báo cáo.

## Pima

| Cột | Vai trò đề xuất | Lý do | Mức chắc chắn |
|---|---|---|---|
| `age` | Nguyên nhân | Có trước bệnh; bệnh không làm thay đổi tuổi | Cao |
| `pedi` | Nguyên nhân | Điểm tiền sử gia đình, đại diện cho yếu tố di truyền | Cao về chiều; trung bình về ý nghĩa, vì đây là điểm tổng hợp |
| `preg` | Nguyên nhân | Số lần mang thai thường có trước chẩn đoán; tương quan mạnh với tuổi (Spearman 0,61) | Trung bình |
| `mass` | Chưa rõ, nghiêng về nguyên nhân | Béo phì làm tăng nguy cơ bệnh, nhưng bệnh và điều trị cũng làm thay đổi cân nặng | Trung bình |
| `skin` | Chưa rõ, đi cùng `mass` | Một cách đo khác của lượng mỡ; 29,6% giá trị bằng 0 | Thấp |
| `pres` | Chưa rõ | Có thể cùng nguyên nhân với bệnh (béo phì, tuổi) thay vì là nguyên nhân hay hệ quả | Thấp |
| `plas` | Hệ quả, nhưng gần như là định nghĩa của nhãn | Xem vấn đề 1 | Trung bình |
| `insu` | Hệ quả | Phản ánh kháng insulin hoặc suy giảm tiết insulin; 48,7% giá trị bằng 0 | Thấp |

Vấn đề cần giải quyết trước khi diễn giải:

1. **Nhãn được định nghĩa một phần bằng glucose.** Theo mô tả trong `pima.arff`, một người được coi là mắc bệnh nếu glucose 2 giờ ≥ 200 mg/dl ở *bất kỳ* lần khám nào, hoặc được phát hiện khi khám thường quy. Giá trị `plas` lớn nhất trong dữ liệu là 199. Vì vậy `plas` ở đây có thể được đo *trước* khi đạt ngưỡng chẩn đoán, và quan hệ "Y gây ra `plas`" chỉ hợp lý nếu Y được hiểu là quá trình bệnh tiềm ẩn.
2. **Số 0 nhiều khả năng là giá trị thiếu** ở `insu`, `skin`, `pres`, `mass`, `plas`. Trung vị `insu` của nhóm mắc bệnh bằng 0. Mô hình tuyến tính của CaRTO đang học cả các số 0 này như giá trị thật.

## Indian liver

| Cột | Vai trò đề xuất | Lý do | Mức chắc chắn |
|---|---|---|---|
| `Age` | Nguyên nhân | Có trước bệnh | Cao về chiều; ảnh hưởng có thể yếu |
| `Gender` | Nguyên nhân | Có trước bệnh. **Đã bị bỏ** trong bản tái hiện (biến phân loại) | Cao về chiều |
| `TB`, `DB` | Hệ quả | Bilirubin tăng khi gan xử lý kém hoặc tắc mật | Cao |
| `Alkphos` | Hệ quả | Tăng khi ứ mật; cũng có nguồn từ xương | Trung bình |
| `Sgpt`, `Sgot` | Hệ quả | Giải phóng khi tế bào gan tổn thương | Cao |
| `ALB` | Hệ quả | Gan tổng hợp albumin; cũng phụ thuộc dinh dưỡng và viêm | Trung bình |
| `TP` | Hệ quả | Tổng protein, gồm albumin và globulin | Trung bình |
| `A/G Ratio` | Hệ quả, là biến suy ra | Tính từ `ALB` và `TP` | Cao |

Vấn đề cần giải quyết trước khi diễn giải:

1. **Thứ tự giữa các xét nghiệm chưa rõ.** Chúng có thể là các hệ quả song song của bệnh, không tạo thành một chuỗi. CaRTO buộc phải có một thứ tự, nên cần thử nhiều thứ tự.
2. **Có ràng buộc số học.** `DB` là một phần của `TB`, `ALB` là một phần của `TP`, và `A/G = ALB / (TP − ALB)` (tương quan với cột có sẵn: 0,85). Mẫu sinh ra có thể vi phạm các ràng buộc này. Nên bỏ `A/G Ratio` khi sinh mẫu rồi tính lại từ `ALB` và `TP`.
3. **Nhãn có thể dựa một phần vào chính các xét nghiệm này.** Cách gán nhãn cần được kiểm tra lại từ nguồn dữ liệu gốc.

## Câu hỏi cho chuyên gia

1. Với Pima, nên xem `mass` và `pres` là nguyên nhân, hệ quả, hay chỉ cùng nguyên nhân với bệnh?
2. `plas` có nên được giữ làm đặc trưng không, khi nhãn được định nghĩa một phần bằng glucose?
3. Với Indian liver, có thứ tự nào giữa các xét nghiệm đủ cơ sở để dùng, hay nên xem chúng là song song?
4. Có nên đưa `Gender` trở lại không? Nếu có, mọi phương pháp so sánh phải được chạy lại với cùng tập đặc trưng.
