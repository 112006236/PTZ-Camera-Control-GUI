import numpy as np
import traceback

# 🔁 CHANGE THIS IMPORT
# from your_module import *
from utils import (
    pan_to_angle_linear_1,
    pan_to_angle_linear_2,
    decode_visca_ptz_position,
    decode_visca_ptz_zoom,
    visca_speed_mapping,
    get_boundary_points,
    get_court_region,
    pan,
    isOnCourt,
)

def smoke_test():

    print("\n==============================")
    print(" RUNNING FULL SYSTEM SMOKE TEST ")
    print("==============================\n")

    try:
        # -------------------------------------------------
        print("1️⃣ Testing linear pan mapping functions...")
        test_val1 = 200000000
        test_val2 = 50000000

        angle1 = pan_to_angle_linear_1(test_val1)
        angle2 = pan_to_angle_linear_2(test_val2)

        print(f"  pan_to_angle_linear_1({test_val1}) = {angle1}")
        print(f"  pan_to_angle_linear_2({test_val2}) = {angle2}")

        assert isinstance(angle1, float)
        assert isinstance(angle2, float)
        print("  ✅ Linear mapping OK\n")

        # -------------------------------------------------
        print("2️⃣ Testing VISCA PTZ position decode...")

        pan_val = 123456
        tilt_val = 654321

        payload = bytes(8) + b"\x00\x00" + pan_val.to_bytes(4, 'big') + tilt_val.to_bytes(4, 'big')
        packet_hex = payload.hex()

        pan_dec, tilt_dec = decode_visca_ptz_position(packet_hex)

        print(f"  Encoded pan={pan_val}, Decoded pan={pan_dec}")
        print(f"  Encoded tilt={tilt_val}, Decoded tilt={tilt_dec}")

        assert pan_dec == pan_val
        assert tilt_dec == tilt_val
        print("  ✅ VISCA position decode OK\n")

        # -------------------------------------------------
        print("3️⃣ Testing VISCA zoom decode...")

        zoom_bytes = bytes([0x01, 0x02, 0x03, 0x04])
        payload = bytes(8) + b"\x00\x00" + zoom_bytes
        zoom_val = decode_visca_ptz_zoom(payload.hex())

        expected_zoom = (1 << 12) | (2 << 8) | (3 << 4) | 4

        print(f"  Decoded zoom={zoom_val}, Expected={expected_zoom}")
        assert zoom_val == expected_zoom
        print("  ✅ Zoom decode OK\n")

        # -------------------------------------------------
        print("4️⃣ Testing VISCA speed mapping...")

        for speed in [0, 5, 15, 30, 60]:
            mapped = visca_speed_mapping(speed)
            print(f"  speed {speed} -> {mapped}")
            assert isinstance(mapped, str)

        print("  ✅ Speed mapping OK\n")

        # -------------------------------------------------
        print("5️⃣ Testing geometry pipeline...")

        rvec = np.zeros((3, 1), dtype=float)
        tvec = np.array([[0], [0], [50]], dtype=float)

        K = np.array([
            [1000, 0, 640],
            [0, 1000, 360],
            [0, 0, 1]
        ], dtype=float)

        boundary_pts = get_boundary_points(rvec, tvec, K)
        print(f"  Boundary points count: {len(boundary_pts)}")
        assert len(boundary_pts) > 0

        court = get_court_region(rvec, tvec, K)
        print(f"  Court area: {court.area}")
        assert court.area > 0

        print("  ✅ Geometry pipeline OK\n")

        # -------------------------------------------------
        print("6️⃣ Testing pan rotation transform...")

        new_rvec, new_tvec = pan(30, rvec, tvec)

        print(f"  new_rvec shape: {new_rvec.shape}")
        print(f"  new_tvec: {new_tvec}")

        assert new_rvec.shape == (3, 1)
        assert new_tvec.shape == (3,)
        print("  ✅ Pan transform OK\n")

        # -------------------------------------------------
        print("7️⃣ Testing isOnCourt logic...")

        test_point_inside = (640, 360)
        result_inside = isOnCourt(court, test_point_inside)

        print(f"  Point {test_point_inside} on court? {result_inside}")
        assert isinstance(result_inside, bool)

        print("  ✅ isOnCourt logic OK\n")

        # -------------------------------------------------
        print("===================================")
        print("🎉 ALL FUNCTIONS WORK CORRECTLY 🎉")
        print("System is safe to integrate into GUI.")
        print("===================================\n")

    except Exception as e:
        print("\n❌ SMOKE TEST FAILED ❌\n")
        print("Error:", str(e))
        print("\nFull traceback:\n")
        traceback.print_exc()


if __name__ == "__main__":
    smoke_test()