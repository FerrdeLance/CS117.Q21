import cv2
import json
import numpy as np

# Danh sách chứa tất cả các bãi đỗ (mỗi bãi là 1 list các điểm)
parking_spots = []
# Bãi đỗ hiện tại đang vẽ
current_spot = []

def draw_polygon(event, x, y, flags, param):
    global current_spot, parking_spots

    if event == cv2.EVENT_LBUTTONDOWN:
        current_spot.append([x, y])

    elif event == cv2.EVENT_RBUTTONDOWN:
        # Click chuột phải để chốt đa giác (ô đỗ xe) hiện tại
        if len(current_spot) >= 3:
            parking_spots.append(current_spot.copy())
            current_spot.clear()
            print(f"Đã lưu ô đỗ xe thứ {len(parking_spots)}")
        else:
            print("Cần ít nhất 3 điểm để tạo thành một ô đỗ xe!")

def main():
    global current_spot, parking_spots
    
    # Thay đường dẫn tới ảnh hoặc frame video của bạn
    image_path = "parking_img.jpg" 
    img = cv2.imread(image_path)
    
    if img is None:
        print("Không tìm thấy ảnh. Vui lòng kiểm tra lại đường dẫn!")
        return

    clone = img.copy()
    cv2.namedWindow("Ve Bai Do Xe")
    cv2.setMouseCallback("Ve Bai Do Xe", draw_polygon)

    print("HƯỚNG DẪN:")
    print("- Click CHUỘT TRÁI để chọn các góc của ô đỗ xe.")
    print("- Click CHUỘT PHẢI để hoàn thành 1 ô.")
    print("- Bấm phím 'c' để xóa làm lại từ đầu.")
    print("- Bấm phím 's' để lưu và thoát.")

    while True:
        temp_img = clone.copy()
        
        # Vẽ các ô đã hoàn thành
        for spot in parking_spots:
            pts = np.array(spot, np.int32).reshape((-1, 1, 2))
            cv2.polylines(temp_img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            
        # Vẽ ô đang vẽ dở
        if len(current_spot) > 0:
            for i in range(len(current_spot)):
                cv2.circle(temp_img, tuple(current_spot[i]), 3, (0, 0, 255), -1)
                if i > 0:
                    cv2.line(temp_img, tuple(current_spot[i-1]), tuple(current_spot[i]), (0, 0, 255), 2)

        cv2.imshow("Ve Bai Do Xe", temp_img)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"): # Xóa tất cả
            parking_spots.clear()
            current_spot.clear()
            print("Đã xóa tất cả!")
        elif key == ord("s"): # Lưu vào file json
            with open("parking_spots.json", "w") as f:
                json.dump(parking_spots, f)
            print("Đã lưu tọa độ vào parking_spots.json")
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()