"""
Visual Feature Extraction from Video

Converts raw video into privacy-preserving numeric features (EAR, MAR, head pose).
No images or face data are saved - only abstract measurements that cannot be used
to identify participants. This is critical for ethics board approval.
"""

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import argparse
from pathlib import Path


# MediaPipe FaceMesh landmark indices (468 landmarks)
# Eye landmarks
LEFT_EYE = [33, 160, 158, 133, 153, 144]  # 6 points around left eye
RIGHT_EYE = [362, 385, 387, 263, 373, 380]  # 6 points around right eye

# Mouth landmarks
MOUTH = [61, 291, 0, 17, 269, 405]  # Outer mouth points

# Face oval for head pose estimation
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def calculate_ear(eye_landmarks):
    """
    Calculate Eye Aspect Ratio (EAR) - a drowsiness and attention indicator.

    EAR drops when eyes close (blinks, drowsiness) and stays low during
    prolonged disengagement. The ratio of vertical to horizontal eye
    opening is robust across different face sizes and camera distances.
    """
    # Vertical distances
    v1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    v2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    # Horizontal distance
    h = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])

    if h == 0:
        return 0.0

    ear = (v1 + v2) / (2.0 * h)
    return ear


def calculate_mar(mouth_landmarks):
    """
    Calculate Mouth Aspect Ratio (MAR) - yawning and speech indicator.

    High MAR can mean yawning (disengagement) or talking (possibly engaged,
    context-dependent). Combined with other features, helps distinguish
    active participation from fatigue.
    """
    # Vertical distance
    v = np.linalg.norm(mouth_landmarks[1] - mouth_landmarks[5])
    # Horizontal distance
    h = np.linalg.norm(mouth_landmarks[0] - mouth_landmarks[3])

    if h == 0:
        return 0.0

    mar = v / h
    return mar


def estimate_head_pose(face_landmarks, image_shape):
    """
    Estimate head orientation to detect looking away from screen.

    Uses PnP (Perspective-n-Point) to map 2D face landmarks to a generic
    3D face model. High yaw = looking left/right, high pitch = looking up/down.
    Engaged learners typically face the screen (low yaw/pitch values).
    """
    h, w = image_shape[:2]

    # 2D image points (selected landmarks) - minimum 6 points required for OpenCV 4.11+
    image_points = np.array([
        face_landmarks[1],    # Nose tip
        face_landmarks[33],   # Left eye left corner
        face_landmarks[263],  # Right eye right corner
        face_landmarks[61],   # Left mouth corner
        face_landmarks[291],  # Right mouth corner
        face_landmarks[199],  # Chin bottom
    ], dtype=np.float64)

    # 3D model points (generic face model)
    model_points = np.array([
        (0.0, 0.0, 0.0),       # Nose tip
        (-30.0, 65.0, -5.0),   # Left eye left corner
        (30.0, 65.0, -5.0),    # Right eye right corner
        (-20.0, -30.0, -5.0),  # Left mouth corner
        (20.0, -30.0, -5.0),   # Right mouth corner
        (0.0, -70.0, -5.0)     # Chin bottom
    ], dtype=np.float64)

    # Camera matrix (assuming centered principal point)
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    # Assume no lens distortion
    dist_coeffs = np.zeros((4, 1))

    # Solve PnP
    success, rotation_vec, translation_vec = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0, 0.0

    # Convert rotation vector to rotation matrix
    rotation_mat, _ = cv2.Rodrigues(rotation_vec)

    # Calculate Euler angles
    sy = np.sqrt(rotation_mat[0, 0] ** 2 + rotation_mat[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.arctan2(rotation_mat[2, 1], rotation_mat[2, 2])
        yaw = np.arctan2(-rotation_mat[2, 0], sy)
        roll = np.arctan2(rotation_mat[1, 0], rotation_mat[0, 0])
    else:
        pitch = np.arctan2(-rotation_mat[1, 2], rotation_mat[1, 1])
        yaw = np.arctan2(-rotation_mat[2, 0], sy)
        roll = 0

    # Convert to degrees
    pitch_deg = np.degrees(pitch)
    yaw_deg = np.degrees(yaw)
    roll_deg = np.degrees(roll)

    return yaw_deg, pitch_deg, roll_deg


def calculate_gaze_deviation(left_eye_landmarks, right_eye_landmarks):
    """
    Calculate gaze deviation as a proxy for attention direction.
    Returns angle in degrees (0 = centered, higher = looking away).
    """
    # Calculate eye centers
    left_center = np.mean(left_eye_landmarks, axis=0)
    right_center = np.mean(right_eye_landmarks, axis=0)

    # Calculate the vector between eyes (should be roughly horizontal when looking forward)
    eye_vector = right_center - left_center

    # Calculate deviation from horizontal (simple proxy)
    # In a more sophisticated version, we'd use iris landmarks
    horizontal_reference = np.array([1.0, 0.0])

    # Normalize
    if np.linalg.norm(eye_vector) == 0:
        return 0.0

    eye_vector_norm = eye_vector / np.linalg.norm(eye_vector)

    # Calculate angle
    cos_angle = np.dot(eye_vector_norm, horizontal_reference)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_angle))

    return angle


def extract_features_from_frame(frame, face_mesh):
    """
    Extract anonymized features from a single frame.
    Returns a dictionary of features or None if no face detected.
    """
    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process with MediaPipe
    results = face_mesh.process(rgb_frame)

    if not results.multi_face_landmarks:
        # No face detected
        return {
            'left_ear': np.nan,
            'right_ear': np.nan,
            'avg_ear': np.nan,
            'mar': np.nan,
            'head_yaw': np.nan,
            'head_pitch': np.nan,
            'head_roll': np.nan,
            'gaze_deviation': np.nan,
            'face_detected': 0
        }

    # Get first face (assume single person)
    face_landmarks = results.multi_face_landmarks[0]

    # Convert landmarks to numpy array (normalized coordinates)
    h, w = frame.shape[:2]
    landmarks = np.array([[lm.x * w, lm.y * h] for lm in face_landmarks.landmark])

    # Extract eye landmarks
    left_eye_lm = landmarks[LEFT_EYE]
    right_eye_lm = landmarks[RIGHT_EYE]

    # Calculate EAR for both eyes
    left_ear = calculate_ear(left_eye_lm)
    right_ear = calculate_ear(right_eye_lm)
    avg_ear = (left_ear + right_ear) / 2.0

    # Extract mouth landmarks and calculate MAR
    mouth_lm = landmarks[MOUTH]
    mar = calculate_mar(mouth_lm)

    # Estimate head pose
    yaw, pitch, roll = estimate_head_pose(landmarks, frame.shape)

    # Calculate gaze deviation
    gaze_dev = calculate_gaze_deviation(left_eye_lm, right_eye_lm)

    return {
        'left_ear': left_ear,
        'right_ear': right_ear,
        'avg_ear': avg_ear,
        'mar': mar,
        'head_yaw': yaw,
        'head_pitch': pitch,
        'head_roll': roll,
        'gaze_deviation': gaze_dev,
        'face_detected': 1
    }


def extract_visual_features(video_path, output_path, sample_rate=1.0):
    """
    Process a video file and export engagement features to CSV.

    Samples at 1 FPS by default because facial features change slowly
    (blinks ~0.3s, yawns ~4s, head turns ~1s). Higher rates would add
    redundant data without improving model accuracy.
    """
    print(f"Processing video: {video_path}")

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps

    print(f"Video: {fps:.1f} fps, {frame_count} frames ({duration:.1f} seconds)")
    print(f"Sampling rate: {sample_rate} frame per second")

    # Calculate frame sampling interval
    frame_interval = int(fps / sample_rate)
    if frame_interval < 1:
        frame_interval = 1

    # Initialize MediaPipe FaceMesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,  # Enable refined landmarks (iris, etc.)
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Storage for features
    features_list = []

    frame_idx = 0
    processed_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Sample frames at specified rate
            if frame_idx % frame_interval == 0:
                timestamp = frame_idx / fps

                if processed_count % 10 == 0:
                    print(f"Processing frame {frame_idx}/{frame_count} ({timestamp:.1f}s)...")

                # Extract features
                features = extract_features_from_frame(frame, face_mesh)
                features['timestamp'] = timestamp

                features_list.append(features)
                processed_count += 1

            frame_idx += 1

    finally:
        cap.release()
        face_mesh.close()

    # Convert to DataFrame
    df = pd.DataFrame(features_list)

    # Reorder columns
    column_order = [
        'timestamp', 'left_ear', 'right_ear', 'avg_ear', 'mar',
        'head_yaw', 'head_pitch', 'head_roll', 'gaze_deviation', 'face_detected'
    ]
    df = df[column_order]

    # Save to CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\nExtracted {len(df)} feature rows")
    print(f"Saved to: {output_path}")
    print("No images saved. Only numeric features extracted.")

    # Print summary statistics
    print("\nFeature Summary:")
    print(f"  Face detected: {df['face_detected'].sum()}/{len(df)} frames")
    if df['face_detected'].sum() > 0:
        detected_df = df[df['face_detected'] == 1]
        print(f"  Avg EAR: {detected_df['avg_ear'].mean():.3f} (±{detected_df['avg_ear'].std():.3f})")
        print(f"  Avg MAR: {detected_df['mar'].mean():.3f} (±{detected_df['mar'].std():.3f})")
        print(f"  Head Yaw range: [{detected_df['head_yaw'].min():.1f}, {detected_df['head_yaw'].max():.1f}] degrees")
        print(f"  Head Pitch range: [{detected_df['head_pitch'].min():.1f}, {detected_df['head_pitch'].max():.1f}] degrees")

    return df


def main():
    parser = argparse.ArgumentParser(
        description='Extract anonymized visual features from video'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='data/sample.mp4',
        help='Input video path (default: data/sample.mp4)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='features/visual.csv',
        help='Output CSV path (default: features/visual.csv)'
    )
    parser.add_argument(
        '--sample_rate',
        type=float,
        default=1.0,
        help='Frames per second to sample (default: 1.0)'
    )

    args = parser.parse_args()

    # Run extraction
    extract_visual_features(
        video_path=args.input,
        output_path=args.output,
        sample_rate=args.sample_rate
    )


if __name__ == '__main__':
    main()
