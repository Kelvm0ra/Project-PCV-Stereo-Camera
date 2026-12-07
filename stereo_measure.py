"""Stereo calibration and 3-D point measurements using OpenCV."""

import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np


BOARD_SIZE = (9, 6)
SQUARE_SIZE_CM = 2.5
MEASUREMENT_POINTS = (
    "puncak kepala",
    "telapak kaki",
    "pojok objek",
    "ujung lebar objek",
    "ujung tinggi objek",
)


def detect_corners(image, board_size):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, board_size)
        if found:
            return corners.astype(np.float32)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, board_size, flags)
    if not found:
        return None

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
        40,
        0.001,
    )
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def open_camera(index, width, height):
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        raise RuntimeError("Tidak dapat membuka kamera dengan indeks {}.".format(index))

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return capture


def resize_preview(image, max_width=800, max_height=600):
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale < 1.0:
        return cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return image


def select_measurement_points(image):
    preview = resize_preview(image)
    points = []
    window = "Klik 5 titik pengukuran"
    preview_height, preview_width = preview.shape[:2]
    image_height, image_width = image.shape[:2]

    def on_mouse(event, x, y, flags, parameter):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(MEASUREMENT_POINTS):
            image_x = int(round(x * image_width / preview_width))
            image_y = int(round(y * image_height / preview_height))
            points.append(
                (
                    min(image_width - 1, image_x),
                    min(image_height - 1, image_y),
                )
            )

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            canvas = preview.copy()
            cv2.rectangle(canvas, (0, 0), (preview_width, 44), (25, 25, 25), -1)
            next_point = min(len(points), len(MEASUREMENT_POINTS) - 1)
            if len(points) < len(MEASUREMENT_POINTS):
                instruction = "Klik {}: {}".format(
                    len(points) + 1, MEASUREMENT_POINTS[next_point]
                )
            else:
                instruction = "5 titik dipilih - Enter: ukur"
            cv2.putText(
                canvas,
                instruction,
                (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "Enter: ukur | U: undo | R: ulang | Q: batal",
                (10, 39),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            for index, (image_x, image_y) in enumerate(points):
                x = int(round(image_x * preview_width / image_width))
                y = int(round(image_y * preview_height / image_height))
                cv2.circle(canvas, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(
                    canvas,
                    str(index + 1),
                    (x + 7, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                return None
            if key == ord("u") and points:
                points.pop()
            elif key == ord("r"):
                points.clear()
            elif key in (10, 13) and len(points) == len(MEASUREMENT_POINTS):
                return points.copy()
    finally:
        cv2.destroyWindow(window)


def capture_calibration(args):
    os.makedirs(os.path.join(args.output, "left"), exist_ok=True)
    os.makedirs(os.path.join(args.output, "right"), exist_ok=True)
    left = open_camera(args.left_camera, args.width, args.height)
    try:
        right = open_camera(args.right_camera, args.width, args.height)
    except RuntimeError:
        left.release()
        raise
    saved = 0

    try:
        print("Tekan C untuk menyimpan pasangan frame, Q untuk selesai.")
        while True:
            grabbed_left = left.grab()
            grabbed_right = right.grab()
            if not grabbed_left or not grabbed_right:
                raise RuntimeError("Gagal mengambil frame dari salah satu kamera.")
            ok_left, frame_left = left.retrieve()
            ok_right, frame_right = right.retrieve()
            if not ok_left or not ok_right:
                raise RuntimeError("Gagal membaca frame dari salah satu kamera.")

            preview = resize_preview(np.hstack((frame_left, frame_right)))
            cv2.putText(
                preview,
                "C: simpan pasangan | Q: selesai | tersimpan: {}".format(saved),
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Kiri | Kanan - Kalibrasi", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                name = "{:04d}.png".format(saved)
                cv2.imwrite(os.path.join(args.output, "left", name), frame_left)
                cv2.imwrite(os.path.join(args.output, "right", name), frame_right)
                saved += 1
                print("Tersimpan:", name)
    finally:
        left.release()
        right.release()
        cv2.destroyAllWindows()

    print("Total pasangan gambar:", saved)
    print("Gerakkan papan dan ambil pasangan dari beragam posisi/sudut.")


def record_video(args):
    output_parent = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_parent, exist_ok=True)
    left = open_camera(args.left_camera, args.width, args.height)
    try:
        right = open_camera(args.right_camera, args.width, args.height)
    except RuntimeError:
        left.release()
        raise

    writer = None
    frame_count = 0
    recording = False
    expected_size = (args.width, args.height)
    try:
        print("Tekan R pada jendela preview untuk mulai merekam, Q untuk keluar.")
        while True:
            grabbed_left = left.grab()
            grabbed_right = right.grab()
            if not grabbed_left or not grabbed_right:
                raise RuntimeError("Gagal mengambil frame dari salah satu kamera.")

            ok_left, frame_left = left.retrieve()
            ok_right, frame_right = right.retrieve()
            if not ok_left or not ok_right:
                raise RuntimeError("Gagal membaca frame dari salah satu kamera.")
            if (
                (frame_left.shape[1], frame_left.shape[0]) != expected_size
                or (frame_right.shape[1], frame_right.shape[0]) != expected_size
            ):
                raise RuntimeError(
                    "Resolusi aktual kamera tidak sesuai {}x{}. "
                    "Periksa mode resolusi kamera.".format(args.width, args.height)
                )

            stereo_frame = np.hstack((frame_left, frame_right))
            preview = resize_preview(stereo_frame)
            if recording:
                writer.write(stereo_frame)
                frame_count += 1
                status = "MEREKAM | Q: selesai | frame: {}".format(frame_count)
            else:
                status = "R: mulai merekam | Q: batal"
            cv2.putText(
                preview,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Stereo side-by-side - Rekam", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r") and not recording:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    args.output,
                    fourcc,
                    args.fps,
                    (args.width * 2, args.height),
                )
                if not writer.isOpened():
                    writer.release()
                    writer = None
                    raise RuntimeError(
                        "Tidak dapat membuat video {}. Coba nama file berakhiran .mp4."
                        .format(args.output)
                    )
                recording = True
                print("Mulai merekam:", args.output)
    finally:
        left.release()
        right.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if frame_count:
        print("Video tersimpan:", args.output)
        print("Jumlah frame:", frame_count)
    else:
        print("Perekaman dibatalkan; tidak ada frame yang direkam.")


def paired_image_paths(directory):
    left_dir = os.path.join(directory, "left")
    right_dir = os.path.join(directory, "right")
    left_paths = sorted(glob.glob(os.path.join(left_dir, "*")))
    right_paths = sorted(glob.glob(os.path.join(right_dir, "*")))
    left_by_name = {os.path.basename(path): path for path in left_paths}
    right_by_name = {os.path.basename(path): path for path in right_paths}
    common = sorted(set(left_by_name) & set(right_by_name))
    if not common:
        raise ValueError(
            "Tidak ada pasangan gambar. Pastikan gambar berada di folder "
            "'left' dan 'right' dengan nama file yang sama."
        )
    unmatched = (set(left_by_name) | set(right_by_name)) - set(common)
    if unmatched:
        print("Peringatan: {} file tanpa pasangan diabaikan.".format(len(unmatched)))
    return [(left_by_name[name], right_by_name[name]) for name in common]


def calibrate(args):
    board_size = (args.board_cols, args.board_rows)
    square_size = args.square_cm
    object_template = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    object_template[:, :2] = (
        np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
        * square_size
    )

    object_points = []
    image_points_left = []
    image_points_right = []
    accepted_pairs = []
    image_size = None

    for left_path, right_path in paired_image_paths(args.pairs):
        image_left = cv2.imread(left_path)
        image_right = cv2.imread(right_path)
        if image_left is None or image_right is None:
            print("Lewati gambar yang tidak dapat dibaca:", left_path, right_path)
            continue
        if image_left.shape[:2] != image_right.shape[:2]:
            print("Lewati pasangan dengan resolusi berbeda:", left_path)
            continue
        current_size = (image_left.shape[1], image_left.shape[0])
        if image_size is not None and current_size != image_size:
            print("Lewati pasangan dengan resolusi yang tidak konsisten:", left_path)
            continue

        corners_left = detect_corners(image_left, board_size)
        corners_right = detect_corners(image_right, board_size)
        if corners_left is None or corners_right is None:
            print("Pola tidak terdeteksi di kedua gambar:", os.path.basename(left_path))
            continue

        image_size = current_size
        object_points.append(object_template.copy())
        image_points_left.append(corners_left)
        image_points_right.append(corners_right)
        accepted_pairs.append((image_left, image_right))

    if len(object_points) < 8:
        raise ValueError(
            "Hanya {} pasangan valid; perlu minimal 8 pasangan, disarankan "
            "15-25 dari posisi dan kemiringan beragam.".format(len(object_points))
        )

    rms_left, camera_left, dist_left, _, _ = cv2.calibrateCamera(
        object_points, image_points_left, image_size, None, None
    )
    rms_right, camera_right, dist_right, _, _ = cv2.calibrateCamera(
        object_points, image_points_right, image_size, None, None
    )
    stereo_rms, camera_left, dist_left, camera_right, dist_right, rotation, translation, _, _ = (
        cv2.stereoCalibrate(
            object_points,
            image_points_left,
            image_points_right,
            camera_left,
            dist_left,
            camera_right,
            dist_right,
            image_size,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                100,
                1e-6,
            ),
            flags=cv2.CALIB_FIX_INTRINSIC,
        )
    )

    rectify_left, rectify_right, projection_left, projection_right, reprojection, _, _ = (
        cv2.stereoRectify(
            camera_left,
            dist_left,
            camera_right,
            dist_right,
            image_size,
            rotation,
            translation,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
    )

    output_parent = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_parent, exist_ok=True)
    np.savez(
        args.output,
        camera_left=camera_left,
        dist_left=dist_left,
        camera_right=camera_right,
        dist_right=dist_right,
        rotation=rotation,
        translation=translation,
        rectify_left=rectify_left,
        rectify_right=rectify_right,
        projection_left=projection_left,
        projection_right=projection_right,
        reprojection=reprojection,
        image_size=np.array(image_size),
        board_size=np.array(board_size),
        square_size_cm=square_size,
    )

    map_left_x, map_left_y = cv2.initUndistortRectifyMap(
        camera_left, dist_left, rectify_left, projection_left, image_size, cv2.CV_32FC1
    )
    map_right_x, map_right_y = cv2.initUndistortRectifyMap(
        camera_right, dist_right, rectify_right, projection_right, image_size, cv2.CV_32FC1
    )
    sample_left, sample_right = accepted_pairs[0]
    rectified_left = cv2.remap(sample_left, map_left_x, map_left_y, cv2.INTER_LINEAR)
    rectified_right = cv2.remap(sample_right, map_right_x, map_right_y, cv2.INTER_LINEAR)
    demo = np.hstack((rectified_left, rectified_right))
    for y in range(0, image_size[1], max(1, image_size[1] // 12)):
        cv2.line(demo, (0, y), (2 * image_size[0] - 1, y), (0, 255, 0), 1)
    demo_path = os.path.join(output_parent, "rectification_check.png")
    cv2.imwrite(demo_path, demo)

    baseline_cm = float(np.linalg.norm(translation))
    print("Pasangan kalibrasi valid:", len(object_points))
    print("Ukuran gambar per kamera:", image_size)
    print("RMS kamera kiri/kanan:", rms_left, "/", rms_right)
    print("RMS stereo:", stereo_rms)
    print("Matriks intrinsik kiri:\n", camera_left)
    print("Distorsi kiri:", dist_left.ravel())
    print("Matriks intrinsik kanan:\n", camera_right)
    print("Distorsi kanan:", dist_right.ravel())
    print("Rotasi stereo:\n", rotation)
    print("Translasi stereo (cm):", translation.ravel())
    print("Baseline (cm):", baseline_cm)
    print("Kalibrasi tersimpan:", args.output)
    print("Cek garis epipolar:", demo_path)


def create_matcher(min_disparity, num_disparities, block_size):
    if num_disparities <= 0 or num_disparities % 16:
        raise ValueError("--num-disparities harus positif dan kelipatan 16.")
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("--block-size harus bilangan ganjil minimal 3.")
    return cv2.StereoSGBM_create(
        minDisparity=min_disparity,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def point_to_3d(
    point,
    disparity,
    focal_x,
    focal_y,
    center_x,
    center_y,
    baseline_cm,
    num_disparities,
):
    u, v = point
    image_height, image_width = disparity.shape
    x, y = int(round(u)), int(round(v))
    if not (0 <= x < image_width and 0 <= y < image_height):
        return None

    for radius, minimum_samples in ((3, 5), (7, 12), (12, 25)):
        patch = disparity[
            max(0, y - radius) : min(image_height, y + radius + 1),
            max(0, x - radius) : min(image_width, x + radius + 1),
        ]
        valid = patch[
            np.isfinite(patch) & (patch > 0) & (patch < num_disparities - 1)
        ]
        if valid.size < minimum_samples:
            continue

        median = float(np.median(valid))
        inliers = valid[np.abs(valid - median) <= max(1.0, 0.1 * median)]
        if inliers.size < 0.6 * minimum_samples:
            continue

        measured_disparity = float(np.median(inliers))
        depth_cm = focal_x * baseline_cm / measured_disparity
        x_cm = (u - center_x) * depth_cm / focal_x
        y_cm = (v - center_y) * depth_cm / focal_y
        return np.array((x_cm, y_cm, depth_cm), dtype=np.float64)
    return None


def measure_points(
    points,
    disparity,
    focal_x,
    focal_y,
    center_x,
    center_y,
    baseline_cm,
    num_disparities,
):
    points_3d = [
        point_to_3d(
            point,
            disparity,
            focal_x,
            focal_y,
            center_x,
            center_y,
            baseline_cm,
            num_disparities,
        )
        for point in points
    ]
    invalid = [
        MEASUREMENT_POINTS[index]
        for index, point in enumerate(points_3d)
        if point is None
    ]
    if invalid:
        return None, invalid

    subject_height = float(np.linalg.norm(points_3d[0] - points_3d[1]))
    object_width = float(np.linalg.norm(points_3d[2] - points_3d[3]))
    object_height = float(np.linalg.norm(points_3d[2] - points_3d[4]))
    results = {
        "subject_distance_cm": float(
            np.median((points_3d[0][2], points_3d[1][2]))
        ),
        "subject_height_cm": subject_height,
        "object_distance_cm": float(points_3d[2][2]),
        "object_width_cm": object_width,
        "object_height_cm": object_height,
    }
    return results, []


def measure_video(args):
    data = np.load(args.calibration)
    image_size = tuple(int(value) for value in data["image_size"])
    baseline_cm = float(np.linalg.norm(data["translation"]))
    focal_x = float(data["projection_left"][0, 0])
    focal_y = float(data["projection_left"][1, 1])
    center_x = float(data["projection_left"][0, 2])
    center_y = float(data["projection_left"][1, 2])
    map_left_x, map_left_y = cv2.initUndistortRectifyMap(
        data["camera_left"],
        data["dist_left"],
        data["rectify_left"],
        data["projection_left"],
        image_size,
        cv2.CV_32FC1,
    )
    map_right_x, map_right_y = cv2.initUndistortRectifyMap(
        data["camera_right"],
        data["dist_right"],
        data["rectify_right"],
        data["projection_right"],
        image_size,
        cv2.CV_32FC1,
    )

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError("Tidak dapat membuka video: {}".format(args.video))
    matcher = create_matcher(args.min_disparity, args.num_disparities, args.block_size)
    csv_parent = os.path.dirname(os.path.abspath(args.csv))
    os.makedirs(csv_parent, exist_ok=True)

    try:
        with open(args.csv, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    "frame",
                    "subject_distance_cm",
                    "subject_width_cm",
                    "subject_height_cm",
                    "object_distance_cm",
                    "object_width_cm",
                    "object_height_cm",
                ]
            )
            frame_number = 0
            print("Tekan M untuk memilih titik pengukuran, Q untuk berhenti.")
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_number += 1
                if frame.shape[1] != image_size[0] * 2 or frame.shape[0] != image_size[1]:
                    raise ValueError(
                        "Ukuran frame video {}x{}; diharapkan {}x{} "
                        "(dua gambar {}x{} berdampingan).".format(
                            frame.shape[1],
                            frame.shape[0],
                            image_size[0] * 2,
                            image_size[1],
                            image_size[0],
                            image_size[1],
                        )
                    )

                left = frame[:, : image_size[0]]
                right = frame[:, image_size[0] :]
                rectified_left = cv2.remap(
                    left, map_left_x, map_left_y, cv2.INTER_LINEAR
                )
                rectified_right = cv2.remap(
                    right, map_right_x, map_right_y, cv2.INTER_LINEAR
                )
                gray_left = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)
                gray_right = cv2.cvtColor(rectified_right, cv2.COLOR_BGR2GRAY)
                disparity = matcher.compute(gray_left, gray_right).astype(np.float32) / 16.0
                disparity[disparity <= args.min_disparity] = 0

                preview = rectified_left.copy()
                cv2.putText(
                    preview,
                    "Frame {} | M: pilih 5 titik | Q: keluar".format(frame_number),
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Stereo - kiri rectified", resize_preview(preview))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key != ord("m"):
                    continue

                points = select_measurement_points(rectified_left)
                if points is None:
                    continue
                result, invalid_points = measure_points(
                    points,
                    disparity,
                    focal_x,
                    focal_y,
                    center_x,
                    center_y,
                    baseline_cm,
                    args.num_disparities,
                )
                if result is None:
                    print(
                        "Frame {}: depth tidak valid pada {}; "
                        "pilih titik di permukaan bertekstur dan coba lagi.".format(
                            frame_number, ", ".join(invalid_points)
                        )
                    )
                    continue

                writer.writerow(
                    [
                        frame_number,
                        "{:.2f}".format(result["subject_distance_cm"]),
                        "",
                        "{:.2f}".format(result["subject_height_cm"]),
                        "{:.2f}".format(result["object_distance_cm"]),
                        "{:.2f}".format(result["object_width_cm"]),
                        "{:.2f}".format(result["object_height_cm"]),
                    ]
                )
                csv_file.flush()
                print(
                    "Frame {}: subjek Z={:.1f} cm, tinggi={:.1f} cm; "
                    "objek Z={:.1f} cm, lebar x tinggi={:.1f} x {:.1f} cm".format(
                        frame_number,
                        result["subject_distance_cm"],
                        result["subject_height_cm"],
                        result["object_distance_cm"],
                        result["object_width_cm"],
                        result["object_height_cm"],
                    )
                )
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print("Hasil ukuran tersimpan di:", args.csv)


def evaluate(args):
    measurements = []
    with open(args.csv, newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            measurements.append(row)
    if not measurements:
        raise ValueError("CSV hasil pengukuran kosong.")

    comparisons = (
        ("Tinggi subjek", "subject_height_cm", args.subject_height_cm),
        ("Lebar objek", "object_width_cm", args.object_width_cm),
        ("Tinggi objek", "object_height_cm", args.object_height_cm),
    )
    print("{:<18} {:>14} {:>14} {:>14} {:>12}".format(
        "Ukuran", "Program (cm)", "Manual (cm)", "Error (cm)", "Error (%)"
    ))
    for label, column, manual_value in comparisons:
        if not np.isfinite(manual_value) or manual_value <= 0:
            raise ValueError("Ukuran manual untuk {} harus lebih besar dari 0.".format(label))
        try:
            values = [float(row[column]) for row in measurements if row.get(column)]
        except (KeyError, ValueError) as error:
            raise ValueError("Nilai kolom {} tidak valid: {}".format(column, error))
        if not values:
            raise ValueError("Tidak ada nilai pengukuran untuk {}.".format(label))
        if not all(np.isfinite(value) for value in values):
            raise ValueError("CSV berisi nilai tidak valid untuk {}.".format(label))
        measured_value = float(np.mean(values))
        absolute_error = abs(measured_value - manual_value)
        percentage_error = absolute_error / manual_value * 100.0
        print(
            "{:<18} {:>14.2f} {:>14.2f} {:>14.2f} {:>11.2f}%".format(
                label,
                measured_value,
                manual_value,
                absolute_error,
                percentage_error,
            )
        )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Kalibrasi stereo dan pengukuran ukuran 2-D dari video."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    capture_parser = commands.add_parser(
        "capture-calibration", help="Ambil pasangan gambar dari dua kamera."
    )
    capture_parser.add_argument("--left-camera", type=int, default=0)
    capture_parser.add_argument("--right-camera", type=int, default=1)
    capture_parser.add_argument("--width", type=int, default=1920)
    capture_parser.add_argument("--height", type=int, default=1080)
    capture_parser.add_argument("--output", default="calibration_pairs")
    capture_parser.set_defaults(func=capture_calibration)

    record_parser = commands.add_parser(
        "record", help="Rekam dua kamera menjadi satu video side-by-side."
    )
    record_parser.add_argument("--left-camera", type=int, default=0)
    record_parser.add_argument("--right-camera", type=int, default=1)
    record_parser.add_argument("--width", type=int, default=1920)
    record_parser.add_argument("--height", type=int, default=1080)
    record_parser.add_argument("--fps", type=float, default=30.0)
    record_parser.add_argument("--output", default="stereo_video.mp4")
    record_parser.set_defaults(func=record_video)

    calibration_parser = commands.add_parser(
        "calibrate", help="Kalibrasi intrinsik, stereo, dan rectification."
    )
    calibration_parser.add_argument("--pairs", default="calibration_pairs")
    calibration_parser.add_argument("--output", default="calibration.npz")
    calibration_parser.add_argument("--board-cols", type=int, default=9)
    calibration_parser.add_argument("--board-rows", type=int, default=6)
    calibration_parser.add_argument("--square-cm", type=float, default=SQUARE_SIZE_CM)
    calibration_parser.set_defaults(func=calibrate)

    measurement_parser = commands.add_parser(
        "measure", help="Hitung disparity dan ukur titik 3D pada video side-by-side."
    )
    measurement_parser.add_argument("--video", required=True)
    measurement_parser.add_argument("--calibration", default="calibration.npz")
    measurement_parser.add_argument("--csv", default="measurements.csv")
    measurement_parser.add_argument("--min-disparity", type=int, default=0)
    measurement_parser.add_argument("--num-disparities", type=int, default=128)
    measurement_parser.add_argument("--block-size", type=int, default=5)
    measurement_parser.set_defaults(func=measure_video)

    evaluation_parser = commands.add_parser(
        "evaluate", help="Bandingkan rata-rata hasil dengan ukuran manual."
    )
    evaluation_parser.add_argument("--csv", default="measurements.csv")
    evaluation_parser.add_argument("--subject-height-cm", type=float, required=True)
    evaluation_parser.add_argument("--object-width-cm", type=float, required=True)
    evaluation_parser.add_argument("--object-height-cm", type=float, required=True)
    evaluation_parser.set_defaults(func=evaluate)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, RuntimeError, cv2.error, OSError) as error:
        print("Error:", error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
