import cv2
import json
import numpy as np
from ultralytics import YOLO

def load_parking_spots(filepath):
    try:
        with open(filepath, "r") as f:
            spots = json.load(f)
        return [np.array(spot, np.int32) for spot in spots]
    except Exception as e:
        print(f"Lỗi khi đọc file JSON: {e}")
        return []

def main():
    # 1. Khởi tạo mô hình YOLOv8 (Tự động tải bản Nano nếu chưa có)
    model = YOLO("yolov8l.pt")
    
    # 2. Tải tọa độ bãi đỗ xe
    parking_spots = load_parking_spots("parking_spots.json")
    if not parking_spots:
        print("Không có dữ liệu bãi đỗ. Hãy chạy roi_selector.py trước!")
        return

    total_spots = len(parking_spots)

    # 3. Mở video (hoặc camera: cap = cv2.VideoCapture(0))
    video_path = "carpark.mp4" 
    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Chạy YOLOv8 chỉ bắt xe ô tô (2), xe buýt (5), xe tải (7)
        results = model.predict(frame, classes=[2, 5, 7], conf=0.3, verbose=False)
        
        # Lấy danh sách điểm tâm của tất cả các xe nhận diện được
        car_centers = []
        for box in results[0].boxes.xyxy:
            x_min, y_min, x_max, y_max = map(int, box.tolist())
            cx = int((x_min + x_max) / 2)
            cy = int((y_min + y_max) / 2)
            car_centers.append((cx, cy))
            
            # Vẽ chấm đỏ ở tâm xe để dễ quan sát (tùy chọn)
            cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)

        occupied_spots = 0

        # 4. Kiểm tra từng bãi đỗ xe
        for spot in parking_spots:
            is_occupied = False
            
            # Kiểm tra xem có tâm xe nào nằm trong đa giác (spot) này không
            for cx, cy in car_centers:
                # Hàm pointPolygonTest trả về >= 0 nếu điểm nằm trong hoặc trên cạnh đa giác
                if cv2.pointPolygonTest(spot, (cx, cy), False) >= 0:
                    is_occupied = True
                    break
            
            # Vẽ bãi đỗ xe dựa trên trạng thái
            if is_occupied:
                color = (0, 0, 255) # Đỏ: Có xe
                occupied_spots += 1
            else:
                color = (0, 255, 0) # Xanh: Trống
                
            cv2.polylines(frame, [spot], isClosed=True, color=color, thickness=2)

        # 5. Thống kê và hiển thị lên màn hình
        free_spots = total_spots - occupied_spots
        
        # Vẽ khung nền đen cho chữ dễ đọc
        cv2.rectangle(frame, (10, 10), (350, 110), (0, 0, 0), -1)
        cv2.putText(frame, f"Tong so cho: {total_spots}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"Da do: {occupied_spots}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, f"Cho trong: {free_spots}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("He Thong Giam Sat Bai Do Xe", frame)
        
        # Bấm 'q' để thoát
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()