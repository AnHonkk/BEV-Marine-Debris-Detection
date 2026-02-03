import cv2
import numpy as np
import json
import os
import pickle
import time
from pathlib import Path

# ROS2 Native Libraries
try:
    from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, PointCloud2
    import sensor_msgs_py.point_cloud2 as pc2
    HAS_ROS2 = True
except ImportError:
    HAS_ROS2 = False
    print("Warning: ROS2 environment not detected.")

def euler_to_rot_matrix(euler_deg):
    """오일러 각도를 회전 행렬로 변환 (XYZ 순서)"""
    x, y, z = [np.radians(a) for a in euler_deg]
    Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

class BEVFusionFullDatasetBuilder:
    def __init__(self, bag_path, output_dir, image_topic='/cam/image_raw', lidar_topic='/points'):
        self.output_dir = Path(output_dir)
        # dataset_v2와 동일한 구조 생성 
        for folder in ["images", "pointclouds", "bev_labels", "calib"]:
            (self.output_dir / folder).mkdir(parents=True, exist_ok=True)
        
        # BEV 및 학습 설정 [cite: 1, 2]
        self.bev_size = 400
        self.resolution = 0.05
        self.range_m = 10.0
        
        # 제공된 캘리브레이션 값 적용
        self.K = np.array([[278.27, 0.0, 328.0], [0.0, 278.27, 184.0], [0.0, 0.0, 1.0]])
        self.D = np.array([-0.333915, 0.214450, -0.011128, 0.001014, 0.000000])
        self.t_vec = np.array([-0.0200, 0.4000, 0.5600])
        self.euler_deg = [4.0000, 100.000, -90.0000]
        
        # camera2lidar 행렬 계산
        self.camera2lidar = np.eye(4)
        self.camera2lidar[:3, :3] = euler_to_rot_matrix(self.euler_deg)
        self.camera2lidar[:3, 3] = self.t_vec
        
        # 클래스 및 상태 관리 
        self.idx = 0
        self.current_class = 2 
        self.poly_points = []
        self.classes = {0: "background", 1: "land", 2: "debris"}
        self.colors = {0: (50, 50, 50), 1: (0, 200, 0), 2: (0, 0, 255)}
        
        # 데이터 로드 (0.5초 간격 샘플링 적용)
        self.bag_path = bag_path
        self.frames = self._load_from_bag(image_topic, lidar_topic, sampling_interval_ns=5e8)
        self._load_progress()

    def _load_from_bag(self, image_topic, lidar_topic, sampling_interval_ns=5e8):
        images, lidars = {}, {}
        storage_options = StorageOptions(uri=str(self.bag_path), storage_id='sqlite3')
        converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
        reader = SequentialReader()
        reader.open(storage_options, converter_options)
        
        last_img_time, last_lidar_time = 0, 0
        print(f"Reading bag: {self.bag_path}...")
        
        while reader.has_next():
            topic, data, timestamp = reader.read_next()
            if topic == image_topic and timestamp - last_img_time >= sampling_interval_ns:
                msg = deserialize_message(data, Image)
                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
                if msg.encoding == 'rgb8': img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                images[timestamp] = img
                last_img_time = timestamp
            elif topic == lidar_topic and timestamp - last_lidar_time >= sampling_interval_ns:
                msg = deserialize_message(data, PointCloud2)
                points_gen = pc2.read_points(msg, field_names=("x", "y", "z", "intensity"), skip_nans=True)
                pts = [(p[0], p[1], p[2], p[3]) for p in points_gen]
                if pts: 
                    lidars[timestamp] = np.array(pts, dtype=np.float32)
                    last_lidar_time = timestamp

        frames = []
        for t in sorted(images.keys()):
            if not lidars: break
            closest_t = min(lidars.keys(), key=lambda lt: abs(lt - t))
            if abs(closest_t - t) < 1e8: # 100ms 동기화
                frames.append({'img': images[t], 'lidar': lidars[closest_t], 'timestamp': t})
        print(f"Loaded {len(frames)} synchronized frames.")
        return frames

    def get_bev_coords(self, points):
        bev_row = ((self.range_m - points[:, 0]) / self.resolution).astype(np.int32)
        bev_col = ((self.range_m - points[:, 1]) / self.resolution).astype(np.int32)
        return bev_row, bev_col

    def lidar_to_bev_bg(self, points):
        bev_img = np.zeros((self.bev_size, self.bev_size, 3), dtype=np.uint8)
        mask = (np.abs(points[:, 0]) < self.range_m) & (np.abs(points[:, 1]) < self.range_m)
        valid_points = points[mask]
        r, c = self.get_bev_coords(valid_points)
        z_norm = np.clip((valid_points[:, 2] + 2.0) / 4.0 * 255, 0, 255).astype(np.uint8)
        for i in range(len(valid_points)):
            if 0 <= r[i] < self.bev_size and 0 <= c[i] < self.bev_size:
                bev_img[r[i], c[i], 2] = max(bev_img[r[i], c[i], 2], z_norm[i])
                bev_img[r[i], c[i], 0] = 100
        return bev_img

    def mouse_callback(self, event, x, y, flags, param):
        if x >= self.bev_size: return
        if event == cv2.EVENT_LBUTTONDOWN: self.poly_points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and self.poly_points: self.poly_points.pop()

    def apply_variable_expansion(self):
        """지정한 영역 내 포인트들을 클래스별 크기로 확장"""
        if len(self.poly_points) < 3: return
        points = self.frames[self.idx]['lidar']
        r, c = self.get_bev_coords(points)
        poly_arr = np.array(self.poly_points, dtype=np.int32)
        
        # Land: 3, Debris: 5 확장
        expand_radius = 3 if self.current_class == 1 else 5 if self.current_class == 2 else 1

        for i in range(len(points)):
            if 0 <= r[i] < self.bev_size and 0 <= c[i] < self.bev_size:
                if cv2.pointPolygonTest(poly_arr, (float(c[i]), float(r[i])), False) >= 0:
                    cv2.circle(self.mask, (c[i], r[i]), expand_radius, self.current_class, -1)

    def erase_polygon_area(self):
        """지우개 기능 (e)"""
        if len(self.poly_points) < 3: return
        poly_arr = np.array(self.poly_points, dtype=np.int32)
        cv2.fillPoly(self.mask, [poly_arr], 0)

    def save_data(self):
        token = f"frame_{self.idx:06d}"
        frame = self.frames[self.idx]
        
        # 파일 저장 (train.py 호환 형식) 
        cv2.imwrite(str(self.output_dir / "images" / f"img_{token}.png"), frame['img'])
        frame['lidar'].tofile(str(self.output_dir / "pointclouds" / f"bev_{token}.bin"))
        np.save(str(self.output_dir / "bev_labels" / f"{token}.npy"), self.mask)
        
        calib_data = {"intrinsic": self.K.tolist(), "camera2lidar": self.camera2lidar.tolist()}
        with open(self.output_dir / "calib" / f"{token}.json", "w") as f:
            json.dump(calib_data, f, indent=2)
            
        with open(self.output_dir / "progress.txt", "w") as f: f.write(str(self.idx))
        print(f"Saved {token}")

    def generate_meta_data(self):
        """종료 시 학습용 pkl 및 json 생성 [cite: 1, 2, 4]"""
        print("\n[Finalizing] Generating meta-data...")
        infos = []
        label_files = sorted((self.output_dir / "bev_labels").glob("*.npy"))
        
        for idx, lp in enumerate(label_files):
            token = lp.stem
            infos.append({
                'sample_idx': idx, 'token': token,
                'pts_path': str(self.output_dir / "pointclouds" / f"bev_{token}.bin"),
                'cam_path': str(self.output_dir / "images" / f"img_{token}.png"),
                'seg_path': str(lp), 'timestamp': idx
            })
        
        # 8:2 분할 및 저장
        split = int(len(infos) * 0.8)
        with open(self.output_dir / "train_infos.pkl", "wb") as f: pickle.dump(infos[:split], f)
        with open(self.output_dir / "val_infos.pkl", "wb") as f: pickle.dump(infos[split:], f)
        
        # dataset_info.json 생성 
        ds_info = {
            "dataset_name": self.output_dir.name, "num_classes": 3, "classes": self.classes,
            "bev_config": {"resolution": 0.05, "bev_h": 400, "bev_w": 400},
            "point_cloud_range": [-10.0, -10.0, -3.0, 10.0, 10.0, 5.0], "voxel_size": [0.05, 0.05, 8.0]
        }
        with open(self.output_dir / "dataset_info.json", "w") as f: json.dump(ds_info, f, indent=2)
        print(f"Done! Created metadata for {len(infos)} samples.")

    def _load_progress(self):
        p_file = self.output_dir / "progress.txt"
        if p_file.exists():
            with open(p_file, 'r') as f: self.idx = int(f.read().strip())

    def run(self):
        cv2.namedWindow("Annotator", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Annotator", self.mouse_callback)
        while 0 <= self.idx < len(self.frames):
            frame = self.frames[self.idx]
            label_path = self.output_dir / "bev_labels" / f"frame_{self.idx:06d}.npy"
            self.mask = np.load(label_path) if label_path.exists() else np.zeros((self.bev_size, self.bev_size), dtype=np.uint8)
            bev_bg = self.lidar_to_bev_bg(frame['lidar'])
            self.poly_points = []
            
            while True:
                vis = bev_bg.copy()
                for c_id, color in self.colors.items():
                    if c_id > 0: vis[self.mask == c_id] = color
                if self.poly_points:
                    pts = np.array(self.poly_points, dtype=np.int32)
                    cv2.polylines(vis, [pts], False, (255, 255, 0), 2)
                
                display = np.hstack([vis, cv2.resize(frame['img'], (self.bev_size, self.bev_size))])
                cv2.putText(display, f"Idx: {self.idx} | {self.classes[self.current_class]}", (10, 25), 1, 1.2, (255,255,255), 2)
                cv2.putText(display, "Enter: Apply | E: Erase | S: Save | A/D: Nav | ESC: Exit", (10, 385), 1, 1.0, (0,255,255), 1)
                
                cv2.imshow("Annotator", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'): self.apply_variable_expansion(); self.poly_points = []
                elif key == ord('e'): self.erase_polygon_area(); self.poly_points = []
                elif key == ord('s'): self.save_data(); self.idx += 1; break
                elif key == ord('a'): self.idx = max(0, self.idx - 1); break
                elif key == ord('d'): self.idx = min(len(self.frames)-1, self.idx + 1); break
                elif key in [ord('0'), ord('1'), ord('2')]: self.current_class = int(chr(key))
                elif key == 27: self.generate_meta_data(); return
        cv2.destroyAllWindows()

if __name__ == "__main__":
    annotator = BEVFusionFullDatasetBuilder(
        bag_path="/home/anhong/BEVFusion/data/bags/test2/test2.db3",
        output_dir="/home/anhong/BEVFusion/data/bevfusion_dataset_2"
    )
    annotator.run()