import numpy as np
from scipy.interpolate import interp1d
import cv2
import shapely
from shapely.geometry import Polygon, box, Point
import os
from pathlib import Path
from scipy.spatial import ConvexHull

# Get project root directory
PROJECT_ROOT = Path(__file__).parent.parent
_DIR = Path(__file__).parent

mapping_data1 = np.load(_DIR / "pan_mapping_function_data.npz")
mapping_data2 = np.load(_DIR / "pan_mapping_function_data2.npz")
pan_mapping_func1 = interp1d(mapping_data1["pan_raw"], mapping_data1["pan_stitched"], kind="linear", fill_value="extrapolate")
pan_mapping_func2 = interp1d(mapping_data2["pan_raw"], mapping_data2["pan_stitched"], kind="linear", fill_value="extrapolate")

def pan_to_angle_linear_1(pan_val):
    x1, y1 = 141148818.011541, 170
    x2, y2 = 257416021.297512, 0
    a = (y2 - y1) / (x2 - x1)
    b = y1 - a * x1
    return a * pan_val + b

def pan_to_angle_linear_2(pan_val):
    x1, y1 = -8102940.25377516, 0
    x2, y2 = 114457266.322609, -170
    a = (y2 - y1) / (x2 - x1)
    b = y1 - a * x1
    return a * pan_val + b

def decode_visca_ptz_position(packet_hex: str):
    data = bytes.fromhex(packet_hex)
    visca_payload = data[8:]
    pan = int.from_bytes(visca_payload[2:6], byteorder='big')
    tilt = int.from_bytes(visca_payload[6:10], byteorder='big')
    return pan, tilt

def decode_visca_ptz_zoom(packet_hex: str):
    data = bytes.fromhex(packet_hex)
    visca_payload = data[8:]
    p, q, r, s = visca_payload[2:6]
    return (p << 12) | (q << 8) | (r << 4) | s

def visca_speed_mapping(speed):
    if speed < 3.1:
        speed_str = "03"
    elif speed < 6.7:
        speed_str = "04"
    elif speed < 11.1:
        speed_str = "05"
    elif speed < 22.7:
        speed_str = "06"
    elif speed < 23.6:
        speed_str = "07"
    elif speed < 26.2:
        speed_str = "08"
    elif speed < 36.3:
        speed_str = "09"
    elif speed < 39.3:
        speed_str = "0A"
    elif speed < 42.9:
        speed_str = "0B"
    elif speed < 47.2:
        speed_str = "0C"
    elif speed < 49.7:
        speed_str = "0D"
    elif speed < 52.4:
        speed_str = "0E"
    elif speed < 53.9:
        speed_str = "0F"
    elif speed < 55.5:
        speed_str = "10"
    elif speed < 57.2:
        speed_str = "11"
    else:
        speed_str = "12"
    return speed_str

def get_boundary_points(rvec, tvec, K, dist=None, samples_per_edge=50):
    edge_lines = [
        (np.array([14, 0, 7.5]), np.array([-14, 0, 7.5])),   # top sideline
        (np.array([-14, 0, 7.5]), np.array([-14, 0, -7.5])), # left baseline
        (np.array([-14, 0, -7.5]), np.array([14, 0, -7.5])), # bottom sideline
        (np.array([14, 0, -7.5]), np.array([14, 0, 7.5])),   # right baseline
    ]

    R, _ = cv2.Rodrigues(rvec)
    boundary_pts_2d = []

    for start, end in edge_lines:
        for i in range(samples_per_edge + 1):
            alpha = i / samples_per_edge
            point_3d = (1 - alpha) * start + alpha * end
            point_cam = R @ point_3d + tvec.ravel()

            if point_cam[2] <= 0:
                point_cam[2] = 0.001  # Avoid division by zero for points behind the camera
                # continue  # Skip points behind the camera
            # else:
            #     print(f"Projected point: {point_cam[:2]} at depth {point_cam[2]}")

            point_2d, _ = cv2.projectPoints(point_cam.reshape(1, 3), np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]]), K, dist)

            if point_2d[0][0][0] < 0:
                point_2d[0][0][0] = 0
            elif point_2d[0][0][0] >= 1920:
                point_2d[0][0][0] = 1919
            if point_2d[0][0][1] < 0:
                point_2d[0][0][1] = 0
            elif point_2d[0][0][1] >= 1080:
                point_2d[0][0][1] = 1079
            # if point_2d[0][0][0] < 0 or point_2d[0][0][0] >= 1920 or point_2d[0][0][1] < 0 or point_2d[0][0][1] >= 1080:
            #     continue  # Skip points outside the image frame

            boundary_pts_2d.append(point_2d[0][0])
    # hull = ConvexHull(np.array(boundary_pts_2d))
    # boundary_pts_2d = [boundary_pts_2d[vertex] for vertex in hull.vertices]
    # print(f"Boundary points: {boundary_pts_2d}\n\n")
    return boundary_pts_2d

def get_court_region(rvec, tvec, K, frame_w, frame_h, dist=None):  # ← add size params
    img_box = box(0, 0, frame_w, frame_h)
    pts = get_boundary_points(rvec, tvec, K, dist)
    # print(f"Boundary points: {pts}\n\n")
    if len(pts) < 3:
        return Polygon(), None
        
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)  # Attempt to fix invalid polygon
    court = img_box.intersection(poly)
    if court.geom_type == 'MultiPolygon':
        court = max(court.geoms, key=lambda p: p.area)
    # elif court.geom_type != 'Polygon':
    #     court = Polygon()  # Return an empty polygon if not a valid type
    return court, pts

def pan(deg, rvec, tvec):
    pan = np.deg2rad(-deg)
    Ry = np.array([
        [np.cos(pan), 0, np.sin(pan), 0],
        [0,           1, 0,           0],
        [-np.sin(pan),0, np.cos(pan), 0],
        [0,           0, 0,           1]
    ])
    R_mat, _ = cv2.Rodrigues(rvec)
    camera_matrix = np.vstack((
        np.hstack((R_mat, tvec.reshape(3, 1))),
        [0, 0, 0, 1]          # ← was np.ones((1, 4))
    ))
    new_T = Ry @ camera_matrix
    new_rvec, _ = cv2.Rodrigues(new_T[:3, :3])
    new_tvec = new_T[:3, 3]
    return new_rvec, new_tvec

def isOnCourt(court, point, min_dist_to_boundary=20):
    if court.is_empty or court.geom_type != 'Polygon':
        return False
    p = Point(point[0], point[1])
    if court.contains(p) and court.exterior.distance(p) > min_dist_to_boundary:
        return True
    return False
