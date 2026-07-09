import cv2
import numpy as np
import os
import subprocess
import tempfile
import imageio_ffmpeg
import google.generativeai as genai
from PIL import Image


def get_ffmpeg_path():
    """Returns the path to the static ffmpeg executable."""
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        print(f"Error getting ffmpeg path from imageio-ffmpeg: {e}")
        return "ffmpeg"  # Fallback to system PATH

def auto_detect_mask(image_path):
    """
    Auto-detects text-like regions in an image and returns a binary mask.
    Works by using thresholding and aspect ratio filtering to find text blocks.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read the source image from: {image_path}")
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Select threshold based on image overall brightness
    mean_val = np.mean(gray)
    if mean_val > 127:
        # Dark text on light background
        _, thresh = cv2.threshold(gray, 85, 255, cv2.THRESH_BINARY_INV)
    else:
        # Light text on dark background
        _, thresh = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)
        
    # Clear borders to prevent edge/frame contours from merging
    border = int(min(img.shape[:2]) * 0.02)
    thresh[:border, :] = 0
    thresh[-border:, :] = 0
    thresh[:, :border] = 0
    thresh[:, -border:] = 0
    
    # Dilate horizontally to merge letters into words/blocks
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    mask = np.zeros(gray.shape, dtype=np.uint8)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        aspect_ratio = w / h if h > 0 else 0
        # Filter for typical horizontal text blocks
        if w > 30 and h > 10 and aspect_ratio > 2.5 and w < img.shape[1] * 0.9 and h < img.shape[0] * 0.2:
            # Add padding
            pad_x = 10
            pad_y = 5
            x_start = max(0, x - pad_x)
            y_start = max(0, y - pad_y)
            x_end = min(img.shape[1], x + w + pad_x)
            y_end = min(img.shape[0], y + h + pad_y)
            cv2.rectangle(mask, (x_start, y_start), (x_end, y_end), 255, -1)
            
    return mask

def gemini_detect_mask(image_path, api_key):
    """
    Auto-detects watermarks, text, and logos in an image using Gemini 2.5 Flash and returns a binary mask.
    """
    try:
        genai.configure(api_key=api_key)
        
        # Load image
        img = Image.open(image_path)
        w, h = img.size
        
        # Call model
        model = genai.GenerativeModel("gemini-2.5-flash")
        prompt = """
        Analyze the image and locate all watermarks, logos, stamps, date/time overlays, and text blocks.
        Return their bounding boxes as a JSON list.
        Each item in the list must be an object with coordinates normalized on a 0-1000 scale:
        {"ymin": integer, "xmin": integer, "ymax": integer, "xmax": integer}
        
        Only locate watermarks, logos, and text overlays that should be removed. Do not include main image content.
        Return ONLY valid JSON (no markdown formatting, no code blocks, just raw JSON text).
        """
        
        response = model.generate_content([img, prompt])
        
        # Initialize binary mask
        mask = np.zeros((h, w), dtype=np.uint8)
        
        import json
        import re
        
        text = response.text.strip()
        # Clean markdown code block wraps if model included them
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text)
            text = re.sub(r"```$", "", text).strip()
            
        boxes = json.loads(text)
        if isinstance(boxes, list):
            for box in boxes:
                ymin = int(box["ymin"] * h / 1000)
                xmin = int(box["xmin"] * w / 1000)
                ymax = int(box["ymax"] * h / 1000)
                xmax = int(box["xmax"] * w / 1000)
                
                # Draw on mask
                cv2.rectangle(mask, (xmin, ymin), (xmax, ymax), 255, -1)
                
        return mask
    except Exception as e:
        print(f"Gemini detection failed: {e}")
        # Fall back to local CV detector
        return auto_detect_mask(image_path)

def inpaint_image(image_path, mask_data, output_path, inpaint_radius=3, method="TELEA"):
    """
    Inpaints the specified image using a binary mask.
    
    :param image_path: Path to the source image.
    :param mask_data: Can be a path to a mask image or a numpy array representing the mask.
    :param output_path: Path where the inpainted image will be saved.
    :param inpaint_radius: Radius of the neighborhood around each point to be inpainted.
    :param method: "TELEA" or "NS".
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read the source image from: {image_path}")

    # Process mask
    if isinstance(mask_data, str):
        mask = cv2.imread(mask_data, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Could not read the mask image from: {mask_data}")
    elif isinstance(mask_data, np.ndarray):
        mask = mask_data.copy()
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Invalid mask format. Must be a file path or numpy array.")

    # Ensure mask has the exact same dimensions as the image
    if img.shape[:2] != mask.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Threshold mask to binary (0 and 255)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # Select inpainting method
    inpaint_flag = cv2.INPAINT_TELEA if method.upper() == "TELEA" else cv2.INPAINT_NS

    # Inpaint
    result = cv2.inpaint(img, mask, inpaintRadius=inpaint_radius, flags=inpaint_flag)

    # Save output
    success = cv2.imwrite(output_path, result)
    if not success:
        raise IOError(f"Failed to write the output image to: {output_path}")

    return True

def inpaint_video(video_path, mask_data, output_path, inpaint_radius=3, method="TELEA", progress_callback=None):
    """
    Inpaints the specified video by applying a static mask to each frame.
    Preserves audio by extracting and merging it back.
    
    :param video_path: Path to the source video.
    :param mask_data: Can be a path to a mask image or a numpy array representing the mask.
    :param output_path: Path where the output video will be saved.
    :param inpaint_radius: Radius of the inpainting.
    :param method: "TELEA" or "NS".
    :param progress_callback: Callback function taking float (0.0 to 1.0) for progress.
    """
    ffmpeg_exe = get_ffmpeg_path()
    
    # 1. Open source video to read specs
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open the video from: {video_path}")
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        total_frames = 1  # Prevent division by zero
        
    # 2. Process the mask image
    if isinstance(mask_data, str):
        mask = cv2.imread(mask_data, cv2.IMREAD_GRAYSCALE)
    elif isinstance(mask_data, np.ndarray):
        mask = mask_data.copy()
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Invalid mask format.")
        
    # Resize mask if needed to match frame dimensions
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    # 3. Find bounding box of mask to optimize frame processing
    # Only inpaint this region rather than the whole frame
    y_indices, x_indices = np.where(mask > 0)
    has_mask = len(x_indices) > 0
    
    if has_mask:
        x_min, y_min = np.min(x_indices), np.min(y_indices)
        x_max, y_max = np.max(x_indices), np.max(y_indices)
        
        # Add a margin of context padding around the watermark area
        padding = 15
        x_start = max(0, x_min - padding)
        y_start = max(0, y_min - padding)
        x_end = min(width, x_max + padding)
        y_end = min(height, y_max + padding)
        
        # Crop mask to ROI
        roi_mask = mask[y_start:y_end, x_start:x_end]
    else:
        x_start, y_start, x_end, y_end = 0, 0, width, height
        roi_mask = mask
        
    # Select inpainting method
    inpaint_flag = cv2.INPAINT_TELEA if method.upper() == "TELEA" else cv2.INPAINT_NS
    
    # Create temp files
    temp_dir = tempfile.gettempdir()
    temp_video_path = os.path.join(temp_dir, next(tempfile._get_candidate_names()) + ".mp4")
    temp_audio_path = os.path.join(temp_dir, next(tempfile._get_candidate_names()) + ".mp3")
    
    # 4. Extract audio from source video
    # We transcode to a standard MP3 audio file. If the file has no audio stream, this will fail.
    # We hide stdout/stderr to keep terminal clean.
    audio_extracted = False
    try:
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = 0
            
        cmd_extract_audio = [
            ffmpeg_exe, "-y",
            "-i", video_path,
            "-vn",
            "-ac", "2",
            "-ar", "44100",
            "-ab", "192k",
            "-f", "mp3",
            temp_audio_path
        ]
        
        process = subprocess.run(
            cmd_extract_audio,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            startupinfo=startupinfo,
            check=True
        )
        audio_extracted = os.path.exists(temp_audio_path) and os.path.getsize(temp_audio_path) > 0
    except Exception as e:
        print(f"No audio extracted (video might have no audio track): {e}")
        audio_extracted = False
        
    # 5. Set up Video Writer for intermediate video
    # We use 'mp4v' or 'XVID' codec for intermediate raw video, fast encoding.
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise IOError("Could not create temporary video writer.")
        
    # 6. Read and process frames
    try:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if has_mask:
                # Crop region of interest
                roi = frame[y_start:y_end, x_start:x_end]
                # Inpaint the region
                inpainted_roi = cv2.inpaint(roi, roi_mask, inpaintRadius=inpaint_radius, flags=inpaint_flag)
                # Paste back into frame
                frame[y_start:y_end, x_start:x_end] = inpainted_roi
                
            out.write(frame)
            frame_idx += 1
            
            # Progress callback
            if progress_callback:
                progress_callback(min(1.0, frame_idx / total_frames))
                
    finally:
        cap.release()
        out.release()
        
    # 7. Merge audio back and re-encode to highly compatible libx264 MP4 format
    try:
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = 0
            
        if audio_extracted:
            # Merge video and audio
            cmd_merge = [
                ffmpeg_exe, "-y",
                "-i", temp_video_path,
                "-i", temp_audio_path,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-map", "0:v:0",
                "-map", "1:a:0",
                output_path
            ]
        else:
            # Direct re-encode without audio
            cmd_merge = [
                ffmpeg_exe, "-y",
                "-i", temp_video_path,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                output_path
            ]
            
        subprocess.run(
            cmd_merge,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            startupinfo=startupinfo,
            check=True
        )
    except Exception as e:
        # Fallback: if re-encoding fails, just copy the raw processed mp4 to destination
        print(f"FFmpeg re-encoding/merge failed: {e}. Falling back to raw OpenCV video.")
        try:
            if os.path.exists(output_path):
                os.remove(output_path)
            os.replace(temp_video_path, output_path)
        except Exception as copy_err:
            raise IOError(f"Could not write final file: {copy_err}")
    finally:
        # Clean up temp files
        try:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
        except Exception:
            pass

    return True
