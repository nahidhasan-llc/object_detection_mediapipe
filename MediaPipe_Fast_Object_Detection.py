import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Setup absolute path resolution dynamically based on script location
script_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(script_dir, 'efficientdet_lite2.tflite')
IMAGE_PATH = os.path.normpath(os.path.join(script_dir, '..', 'sample_images', 'fruits.jpg'))

# Official download URL for the Google MediaPipe model
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite"

# 2. Check if the model exists. If not, download it automatically!
if not os.path.exists(MODEL_PATH):
    print("----------------------------------------------------------------")
    print("⏳ Model file missing. Downloading 'efficientdet_lite2.tflite'...")
    print("Please hold on, this is a ~25MB download...")
    print("----------------------------------------------------------------")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("✅ Download Complete! Model saved successfully.")
    except Exception as e:
        print(f"❌ Failed to download model automatically. Error: {e}")
        exit()

# 3. Safety verification check for the target image
img = cv2.imread(IMAGE_PATH)
if img is None:
    print(f"\n❌ Error: Could not read your image at '{IMAGE_PATH}'.")
    print("Please ensure your image file is named exactly 'img.png' and is inside the folder.")
    exit()

# 4. Configure MediaPipe Object Detector Task Options
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.ObjectDetectorOptions(
    base_options=base_options,
    score_threshold=0.5, # Discard predictions with less than 50% confidence
    running_mode=vision.RunningMode.IMAGE
)

print("\nInitializing MediaPipe Object Detector...")
with vision.ObjectDetector.create_from_options(options) as detector:
    
    # 5. Convert OpenCV image matrix format (BGR) to MediaPipe Image object (RGB)
    rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    
    # Run synchronous inference detection
    detection_result = detector.detect(mp_image)
    
    # 6. Parse and draw detection overlays on the original BGR frame
    if not detection_result.detections:
        print("No objects detected above the threshold.")
    else:
        print(f"Detected {len(detection_result.detections)} object(s).")
        
        for detection in detection_result.detections:
            # Extract bounding box attributes
            bbox = detection.bounding_box
            start_x = int(bbox.origin_x)
            start_y = int(bbox.origin_y)
            width = int(bbox.width)
            height = int(bbox.height)
            end_x = start_x + width
            end_y = start_y + height
            
            # Extract categorical labels and confidence score metrics
            category = detection.categories[0]
            label_name = category.category_name
            confidence_score = category.score
            
            # Draw rectangle box overlay (Green, Thickness = 2)
            cv2.rectangle(img, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
            
            # Generate descriptor text background string ribbon
            display_text = f"{label_name}: {confidence_score:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            # Draw a solid background rectangle behind text to make it easily readable
            cv2.rectangle(img, (start_x, start_y - text_h - 10), (start_x + text_w, start_y), (0, 255, 0), -1)
            
            # Draw white text over the green background bar
            cv2.putText(img, display_text, (start_x, start_y - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # 7. Render Output Windows
    cv2.imshow("MediaPipe Fast Object Detection Result", img)
    print("Window opened successfully! Press any key on your keyboard while focused on the image window to close it.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()