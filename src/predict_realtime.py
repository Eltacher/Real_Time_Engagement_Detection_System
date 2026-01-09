"""
Real-Time Engagement Detection Demo

Live webcam demo that displays engagement scores using a trained ML model.
Part of the e-learning engagement detection capstone project.

The system extracts facial features (EAR, MAR, head pose, gaze) at 1 Hz,
runs inference, and displays a rolling 5-second average score on screen.
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from collections import deque


# MediaPipe FaceMesh landmark indices for EAR/MAR calculation
# These specific points outline the eye/mouth contours needed for aspect ratios
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 0, 17, 269, 405]


def calculate_ear(eye_landmarks):
    """
    Calculate Eye Aspect Ratio (EAR) - a drowsiness/blink indicator.

    EAR drops significantly when eyes close, making it useful for
    detecting disengagement (prolonged low EAR = drowsy/distracted).
    """
    v1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    v2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    h = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])

    if h == 0:
        return 0.0

    return (v1 + v2) / (2.0 * h)


def calculate_mar(mouth_landmarks):
    """
    Calculate Mouth Aspect Ratio (MAR) - indicates yawning or talking.

    High MAR suggests yawning (disengagement) or speaking (engagement,
    depending on context). Used as one of several engagement signals.
    """
    v = np.linalg.norm(mouth_landmarks[1] - mouth_landmarks[5])
    h = np.linalg.norm(mouth_landmarks[0] - mouth_landmarks[3])

    if h == 0:
        return 0.0

    return v / h


def estimate_head_pose(face_landmarks, image_shape):
    """
    Estimate head pose (yaw, pitch, roll) using PnP algorithm.

    Head orientation indicates attention direction - looking away from
    the screen (high yaw/pitch) suggests disengagement.

    Returns angles in degrees: (yaw, pitch, roll).
    """
    h, w = image_shape[:2]

    # Key facial points for pose estimation (nose, eyes, mouth corners, chin)
    image_points = np.array([
        face_landmarks[1],    # Nose tip
        face_landmarks[33],   # Left eye corner
        face_landmarks[263],  # Right eye corner
        face_landmarks[61],   # Left mouth corner
        face_landmarks[291],  # Right mouth corner
        face_landmarks[199],  # Chin
    ], dtype=np.float64)

    # Generic 3D face model (approximate real-world coordinates in mm)
    model_points = np.array([
        (0.0, 0.0, 0.0),
        (-30.0, 65.0, -5.0),
        (30.0, 65.0, -5.0),
        (-20.0, -30.0, -5.0),
        (20.0, -30.0, -5.0),
        (0.0, -70.0, -5.0)
    ], dtype=np.float64)

    # Approximate camera intrinsics (assumes camera centered, no distortion)
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))

    # Solve PnP
    success, rotation_vec, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0, 0.0

    # Convert to rotation matrix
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

    return np.degrees(yaw), np.degrees(pitch), np.degrees(roll)


def calculate_gaze_deviation(left_eye_landmarks, right_eye_landmarks):
    """
    Calculate gaze deviation angle from horizontal.

    Measures how tilted the eye-line is from horizontal, which can indicate
    head tilt or looking up/down. Returns angle in degrees (0 = looking straight).
    """
    left_center = np.mean(left_eye_landmarks, axis=0)
    right_center = np.mean(right_eye_landmarks, axis=0)

    eye_vector = right_center - left_center
    horizontal_reference = np.array([1.0, 0.0])

    if np.linalg.norm(eye_vector) == 0:
        return 0.0

    eye_vector_norm = eye_vector / np.linalg.norm(eye_vector)
    cos_angle = np.dot(eye_vector_norm, horizontal_reference)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_angle))

    return angle


def extract_features_from_frame(frame, face_mesh):
    """
    Extract engagement-related facial features from a single video frame.

    Uses MediaPipe FaceMesh to detect faces and extract:
    - Eye Aspect Ratio (EAR): drowsiness indicator
    - Mouth Aspect Ratio (MAR): yawning indicator
    - Head pose (yaw, pitch, roll): attention direction
    - Gaze deviation: looking away indicator

    Only extracts features when exactly 1 face is detected.
    Multiple faces trigger a warning state (score paused).

    Returns:
        dict with feature values, or NaN if face not usable
    """
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    num_faces = len(results.multi_face_landmarks) if results.multi_face_landmarks else 0
    face_detected = 1 if num_faces >= 1 else 0
    multi_face = 1 if num_faces >= 2 else 0

    # Return NaN features if face count is not exactly 1
    if num_faces != 1:
        return {
            'left_ear': np.nan, 'right_ear': np.nan, 'avg_ear': np.nan,
            'mar': np.nan, 'head_yaw': np.nan, 'head_pitch': np.nan,
            'head_roll': np.nan, 'gaze_deviation': np.nan,
            'face_detected': face_detected, 'multi_face': multi_face,
            'num_faces': num_faces
        }

    # Extract landmarks and convert to pixel coordinates
    face_landmarks = results.multi_face_landmarks[0]
    h, w = frame.shape[:2]
    landmarks = np.array([[lm.x * w, lm.y * h] for lm in face_landmarks.landmark])

    # Compute all engagement features
    left_eye_lm = landmarks[LEFT_EYE]
    right_eye_lm = landmarks[RIGHT_EYE]
    mouth_lm = landmarks[MOUTH]

    left_ear = calculate_ear(left_eye_lm)
    right_ear = calculate_ear(right_eye_lm)
    avg_ear = (left_ear + right_ear) / 2.0
    mar = calculate_mar(mouth_lm)
    yaw, pitch, roll = estimate_head_pose(landmarks, frame.shape)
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
        'face_detected': face_detected,
        'multi_face': multi_face,
        'num_faces': num_faces
    }


def compute_text_params(frame_width, frame_height):
    # Base resolution: 1280x720
    scale_factor = frame_width / 1280.0

    # Auto-scale font sizes (clamped for readability)
    fontScale_title = np.clip(1.6 * scale_factor, 0.7, 2.2)
    fontScale_small = np.clip(1.0 * scale_factor, 0.5, 1.6)

    # Auto-scale thickness
    thickness = max(2, round(3 * scale_factor))

    return {
        'fontScale_title': fontScale_title,
        'fontScale_small': fontScale_small,
        'thickness': thickness
    }


def run_realtime_demo(model_path, output_csv, display_interval=5.0,
                      width=1280, height=720, fps=30):
    """
    Main demo loop: capture frames, extract features, predict engagement.

    The loop runs at camera FPS but only extracts features at 1 Hz to reduce
    CPU load. Predictions are averaged over 5 seconds to smooth momentary
    fluctuations (e.g., brief blinks shouldn't tank the score).

    Multi-face detection pauses scoring because the model was trained on
    single-user scenarios - mixed faces would produce meaningless predictions.
    """

    # ===================================================
    # 1. LOAD MODEL
    # ===================================================

    print("\n" + "="*60)
    print("  REAL-TIME ENGAGEMENT DETECTION DEMO")
    print("="*60)

    print(f"\n[1/4] Loading model from: {model_path}")

    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"  [OK] Model loaded: {type(model).__name__}")
    except FileNotFoundError:
        print(f"  [ERROR] Model not found: {model_path}")
        print("  Please run: python src/train_model.py --binary-labels --cv-strategy video")
        return
    except Exception as e:
        print(f"  [ERROR] Failed to load model: {e}")
        return

    # Define feature names (must match training order)
    feature_names = ['left_ear', 'right_ear', 'avg_ear', 'mar',
                     'head_yaw', 'head_pitch', 'head_roll',
                     'gaze_deviation', 'face_detected']

    # ===================================================
    # 2. INITIALIZE WEBCAM
    # ===================================================

    print("\n[2/4] Initializing webcam...")

    # Try multiple camera indices
    cap = None
    for idx in [0, 1, 2]:
        test_cap = cv2.VideoCapture(idx)
        if test_cap.isOpened():
            cap = test_cap
            print(f"  [OK] Using camera index {idx}")
            break
        test_cap.release()

    if cap is None:
        print("  [ERROR] Cannot access webcam")
        print("  Troubleshooting:")
        print("    1. Check if another app is using the camera")
        print("    2. Check camera permissions in Windows Settings")
        return

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"  Requested: {width}x{height} @ {fps} FPS")
    print(f"  Actual: {actual_width}x{actual_height} @ {actual_fps:.0f} FPS")

    if actual_width != width or actual_height != height:
        print(f"  [WARNING] Camera doesn't support requested resolution")

    # Compute text parameters based on actual resolution
    text_params = compute_text_params(actual_width, actual_height)

    print(f"  Text scaling: title={text_params['fontScale_title']:.2f}, "
          f"small={text_params['fontScale_small']:.2f}, "
          f"thickness={text_params['thickness']}")

    # ===================================================
    # 3. INITIALIZE MEDIAPIPE
    # ===================================================

    print("\n[3/4] Initializing MediaPipe FaceMesh...")

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=5,  # Detect up to 5 faces for multi-face warning
        refine_landmarks=True,
        min_detection_confidence=0.4,  # Lower threshold to catch angled faces
        min_tracking_confidence=0.4
    )

    print("  [OK] FaceMesh ready (max 5 faces)")

    # ===================================================
    # 4. INITIALIZE CSV LOGGING
    # ===================================================

    print(f"\n[4/4] Setting up CSV logging: {output_csv}")

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    csv_file = open(output_path, 'w', newline='')
    csv_writer = csv.DictWriter(csv_file, fieldnames=[
        'elapsed_sec', 'wall_time', 'engagement_proba',
        'engagement_score_5s', 'face_detected', 'multi_face',
        'num_faces', 'single_face_count', 'no_face_count', 'multi_face_count'
    ])
    csv_writer.writeheader()

    print("  [OK] CSV file ready")

    # ===================================================
    # 5. MAIN LOOP
    # ===================================================

    print("\n" + "="*60)
    print("  DEMO STARTING - Press ESC to exit")
    print("="*60 + "\n")

    # Rolling buffers for 5-second averaging
    proba_buffer = deque(maxlen=5)
    num_faces_buffer = deque(maxlen=5)

    last_inference_time = 0
    last_display_update = 0
    start_time = time.time()

    display_text = "INITIALIZING..."
    display_color = (128, 128, 128)  # Gray

    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("\n[WARNING] Failed to read frame from camera")
                break

            current_time = time.time()
            elapsed_sec = current_time - start_time
            frame_count += 1

            # ===================================================
            # INFERENCE: 1 Hz (every 1 second)
            # ===================================================

            # Compute single_face_count for logging (updated at 1 Hz)
            single_face_count = sum(1 for nf in num_faces_buffer if nf == 1) if len(num_faces_buffer) > 0 else 0

            if current_time - last_inference_time >= 1.0:
                # Extract features
                features = extract_features_from_frame(frame, face_mesh)

                # Update face count buffer
                num_faces_buffer.append(features['num_faces'])

                # Compute probability ONLY if exactly 1 face
                proba_engaged = np.nan

                if features['num_faces'] == 1:
                    # Valid features - make prediction
                    try:
                        # Prepare feature vector (must match training order)
                        X = np.array([[features[f] for f in feature_names]])

                        # Check for NaN values
                        if np.isnan(X).any():
                            print(f"  [WARNING] NaN in features at {elapsed_sec:.1f}s")
                            proba_engaged = np.nan
                        else:
                            # Get prediction and probability
                            proba = model.predict_proba(X)[0]
                            proba_engaged = proba[1]  # Probability of class 1 (engaged)

                            # Add to probability buffer
                            proba_buffer.append(proba_engaged)

                    except Exception as e:
                        print(f"  [ERROR] Prediction failed: {e}")
                        proba_engaged = np.nan

                # Get timestamp
                wall_time = datetime.now().isoformat()

                # Calculate counts from buffer
                single_face_count = sum(1 for nf in num_faces_buffer if nf == 1)
                no_face_count = sum(1 for nf in num_faces_buffer if nf == 0)
                multi_face_count = sum(1 for nf in num_faces_buffer if nf >= 2)

                # Log to CSV
                log_row = {
                    'elapsed_sec': elapsed_sec,
                    'wall_time': wall_time,
                    'engagement_proba': proba_engaged,
                    'engagement_score_5s': np.nan,  # Updated in display section
                    'face_detected': features['face_detected'],
                    'multi_face': features['multi_face'],
                    'num_faces': features['num_faces'],
                    'single_face_count': single_face_count,
                    'no_face_count': no_face_count,
                    'multi_face_count': multi_face_count
                }
                csv_writer.writerow(log_row)

                last_inference_time = current_time

            # ===================================================
            # DISPLAY UPDATE: 0.2 Hz (every 5 seconds)
            # ===================================================

            if current_time - last_display_update >= display_interval or last_display_update == 0:
                # Calculate counts from 5-second buffer
                single_face_count = sum(1 for nf in num_faces_buffer if nf == 1)
                no_face_count = sum(1 for nf in num_faces_buffer if nf == 0)
                multi_face_count = sum(1 for nf in num_faces_buffer if nf >= 2)
                problem_count = no_face_count + multi_face_count  # Total problematic ticks
                buffer_size = len(num_faces_buffer)

                # Get valid probabilities
                valid_probas = [p for p in proba_buffer if not np.isnan(p)]
                engagement_score = np.nan

                # Simple 3-tier system based on 5-second window:
                #   RED = Majority problems (3+/5) - score paused
                #   ORANGE = Minority problems (1-2/5) - show partial score
                #   GREEN = No problems (0/5) - show full score

                if buffer_size < 3:
                    # Not enough data yet
                    display_text = "INITIALIZING..."
                    display_color = (128, 128, 128)  # Gray

                elif problem_count >= 3:
                    # RED: Majority of 5 seconds had issues - score paused
                    if multi_face_count > no_face_count:
                        display_text = "MULTIPLE FACES / SCORE PAUSED"
                    else:
                        display_text = "NO FACE DETECTED / SCORE PAUSED"
                    display_color = (0, 0, 255)  # Red
                    engagement_score = np.nan

                elif problem_count >= 1:
                    # ORANGE: Some issues (1-2/5) - show partial score if available
                    if len(valid_probas) >= 1:
                        engagement_score = int(np.mean(valid_probas) * 100)
                        display_text = f"Engagement: {engagement_score}% (partial)"
                        display_color = (0, 165, 255)  # Orange
                    else:
                        if multi_face_count > no_face_count:
                            display_text = "MULTIPLE FACES DETECTED"
                        else:
                            display_text = "NO FACE DETECTED"
                        display_color = (0, 165, 255)  # Orange

                else:
                    # GREEN: No problems - show full score
                    if len(valid_probas) >= 3:
                        engagement_score = int(np.mean(valid_probas) * 100)
                        display_text = f"Engagement: {engagement_score}%"
                        display_color = (0, 255, 0)  # Green
                    else:
                        display_text = "INSUFFICIENT DATA"
                        display_color = (0, 165, 255)  # Orange

                last_display_update = current_time

            # ===================================================
            # RENDER: Display current score with auto-scaled text
            # ===================================================

            elapsed_sec_int = int(elapsed_sec)

            # Calculate positions (relative to frame size)
            margin_x = int(actual_width * 0.05)  # 5% margin
            title_y = int(actual_height * 0.15)  # 15% from top
            time_y = int(actual_height * 0.25)   # 25% from top
            exit_y = int(actual_height * 0.95)   # 95% from top (near bottom)

            # Main engagement/warning text (text-only, same style for all states)
            cv2.putText(frame, display_text, (margin_x, title_y),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       text_params['fontScale_title'],
                       display_color,
                       text_params['thickness'])

            # Elapsed time (smaller text)
            cv2.putText(frame, f"Elapsed: {elapsed_sec_int}s", (margin_x, time_y),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       text_params['fontScale_small'],
                       (255, 255, 255),
                       max(2, text_params['thickness'] - 1))

            # Exit hint (bottom, small gray text)
            cv2.putText(frame, "ESC to exit", (margin_x, exit_y),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       text_params['fontScale_small'] * 0.6,
                       (150, 150, 150),
                       max(1, text_params['thickness'] - 1))

            # Show frame
            cv2.imshow('Engagement Detection Demo', frame)

            # ===================================================
            # EXIT HANDLING
            # ===================================================

            # Check for ESC key or window close
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC key
                print("\n[OK] Demo stopped by user (ESC)")
                break

            # Check for window close (X button)
            try:
                if cv2.getWindowProperty('Engagement Detection Demo', cv2.WND_PROP_VISIBLE) < 1:
                    print("\n[OK] Window closed by user")
                    break
            except cv2.error:
                # Window was destroyed
                break

    except KeyboardInterrupt:
        print("\n[OK] Demo stopped by user (Ctrl+C)")

    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Cleanup
        print("\nCleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        face_mesh.close()
        csv_file.close()

        print(f"[OK] Predictions saved to: {output_csv}")
        print(f"[OK] Total frames processed: {frame_count}")
        print(f"[OK] Total time: {elapsed_sec:.1f} seconds")
        print("\nDemo complete!\n")


def main():
    parser = argparse.ArgumentParser(
        description='Real-time engagement detection from webcam',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run demo (default: 720p @ 30 FPS)
  python src/predict_realtime.py

  # Use a specific model
  python src/predict_realtime.py --model models/rf_binary_final.pkl
        """
    )

    # Model and output
    parser.add_argument(
        '--model',
        type=str,
        default='models/engagement_model.pkl',
        help='Path to trained model (default: models/engagement_model.pkl)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='predictions/live_demo_{timestamp}.csv',
        help='Output CSV path (default: predictions/live_demo_TIMESTAMP.csv)'
    )

    # Display settings
    parser.add_argument(
        '--display-interval',
        type=float,
        default=5.0,
        help='Seconds between display updates (default: 5.0)'
    )

    # Camera settings (default: 720p @ 30fps)
    parser.add_argument(
        '--width',
        type=int,
        default=1280,
        help='Camera width in pixels (default: 1280)'
    )
    parser.add_argument(
        '--height',
        type=int,
        default=720,
        help='Camera height in pixels (default: 720)'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=30,
        help='Camera FPS (default: 30)'
    )

    args = parser.parse_args()

    # Model selection prompt (unless explicitly specified via --model)
    if args.model == 'models/engagement_model.pkl':
        models_dir = Path('models')
        available_models = list(models_dir.glob('*.pkl'))

        if len(available_models) > 1:
            print("\n" + "="*50)
            print("MODEL SELECTION")
            print("="*50)
            print("\nAvailable models:")
            for i, model_path in enumerate(available_models, 1):
                print(f"  [{i}] {model_path.name}")

            print(f"\nPress Enter for default [{Path(args.model).name}]")
            print("Or enter number to select a different model: ", end="")

            try:
                choice = input().strip()
                if choice:
                    choice_idx = int(choice) - 1
                    if 0 <= choice_idx < len(available_models):
                        args.model = str(available_models[choice_idx])
                        print(f"Selected: {args.model}")
                    else:
                        print(f"Invalid choice. Using default: {args.model}")
                else:
                    print(f"Using default: {args.model}")
            except (ValueError, EOFError):
                print(f"Using default: {args.model}")

            print()

    # Generate timestamped output path
    if '{timestamp}' in args.output:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_csv = args.output.replace('{timestamp}', timestamp)
    else:
        output_csv = args.output

    # Run demo
    run_realtime_demo(
        model_path=args.model,
        output_csv=output_csv,
        display_interval=args.display_interval,
        width=args.width,
        height=args.height,
        fps=args.fps
    )


if __name__ == '__main__':
    main()
