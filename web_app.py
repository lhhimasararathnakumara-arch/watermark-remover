import os
import uuid
import base64
import threading
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory, url_for

# Import the core watermark remover functions
import watermark_remover

app = Flask(__name__, static_folder="static", template_folder="templates")

# Configuration
UPLOAD_FOLDER = os.path.join(os.getcwd(), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Global state to keep track of asynchronous video processing tasks
# Structure: { task_id: { "progress": float, "status": str, "output_file": str, "error": str } }
video_tasks = {}
video_tasks_lock = threading.Lock()

def get_unique_filename(filename):
    ext = os.path.splitext(filename)[1]
    return f"{uuid.uuid4()}{ext}"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/uploads/<filename>")
def serve_upload(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    filename = get_unique_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Determine if it's an image or video based on extension
    _, ext = os.path.splitext(filename)
    ext = ext.lower()
    
    image_exts = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
    video_exts = [".mp4", ".avi", ".mov", ".mkv", ".webm"]

    if ext in image_exts:
        # Load image with OpenCV to get size
        img = cv2.imread(filepath)
        if img is None:
            os.remove(filepath)
            return jsonify({"error": "Invalid image file"}), 400
        
        h, w = img.shape[:2]
        return jsonify({
            "type": "image",
            "filename": filename,
            "url": f"/uploads/{filename}",
            "width": w,
            "height": h
        })
        
    elif ext in video_exts:
        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            os.remove(filepath)
            return jsonify({"error": "Invalid video file"}), 400
            
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        # Read the first frame as the initial preview
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            os.remove(filepath)
            return jsonify({"error": "Failed to read video frames"}), 400
            
        # Save preview frame
        preview_filename = f"preview_{uuid.uuid4()}.jpg"
        preview_filepath = os.path.join(app.config["UPLOAD_FOLDER"], preview_filename)
        cv2.imwrite(preview_filepath, frame)
        
        return jsonify({
            "type": "video",
            "filename": filename,
            "url": f"/uploads/{filename}",
            "width": w,
            "height": h,
            "fps": fps,
            "total_frames": total_frames,
            "duration": duration,
            "preview_url": f"/uploads/{preview_filename}"
        })
    else:
        os.remove(filepath)
        return jsonify({"error": f"Unsupported file extension: {ext}"}), 400

@app.route("/api/preview-frame", methods=["POST"])
def api_preview_frame():
    """Extracts a specific frame of a video for scrubbing/preview."""
    data = request.json or {}
    filename = data.get("filename")
    frame_idx = data.get("frame_idx", 0)
    
    if not filename:
        return jsonify({"error": "Filename is required"}), 400
        
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "Video file not found"}), 404
        
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return jsonify({"error": "Could not open video"}), 400
        
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        return jsonify({"error": "Could not extract frame"}), 400
        
    # Save the frame
    preview_filename = f"preview_{uuid.uuid4()}.jpg"
    preview_filepath = os.path.join(app.config["UPLOAD_FOLDER"], preview_filename)
    cv2.imwrite(preview_filepath, frame)
    
    return jsonify({
        "preview_url": f"/uploads/{preview_filename}"
    })

@app.route("/api/auto-detect", methods=["POST"])
def api_auto_detect():
    """Auto-detects watermark text on an image/video frame and returns a mask."""
    data = request.json or {}
    filename = data.get("filename")
    api_key = data.get("api_key") or os.environ.get("GEMINI_API_KEY")
    
    if not filename:
        return jsonify({"error": "Filename is required"}), 400
        
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "Source file not found"}), 404

    # If it's a video, we need to extract a frame to detect
    _, ext = os.path.splitext(filename)
    ext = ext.lower()
    video_exts = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    
    process_path = filepath
    temp_frame_path = None
    if ext in video_exts:
        cap = cv2.VideoCapture(filepath)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return jsonify({"error": "Failed to read video frame"}), 400
        
        temp_frame_path = os.path.join(app.config["UPLOAD_FOLDER"], f"temp_detect_{uuid.uuid4()}.jpg")
        cv2.imwrite(temp_frame_path, frame)
        process_path = temp_frame_path

    try:
        # Generate the binary mask
        if api_key:
            binary_mask = watermark_remover.gemini_detect_mask(process_path, api_key)
        else:
            binary_mask = watermark_remover.auto_detect_mask(process_path)
        
        # We need to return this mask as a 4-channel Base64 PNG so the frontend can draw it.
        # The frontend uses RGBA with Red=229, Green=46, Blue=46, Alpha=255 for the drawn mask.
        h, w = binary_mask.shape
        rgba_mask = np.zeros((h, w, 4), dtype=np.uint8)
        
        # Find where the mask is active
        active_pixels = binary_mask > 0
        rgba_mask[active_pixels] = [46, 46, 229, 255] # BGRA format for OpenCV
        
        # Encode to PNG
        _, encoded = cv2.imencode(".png", rgba_mask)
        b64_string = base64.b64encode(encoded).decode("utf-8")
        
        return jsonify({
            "status": "success",
            "mask_base64": f"data:image/png;base64,{b64_string}"
        })
    except Exception as e:
        return jsonify({"error": f"Auto-detection failed: {str(e)}"}), 500
    finally:
        if temp_frame_path and os.path.exists(temp_frame_path):
            os.remove(temp_frame_path)

def process_video_async(task_id, source_path, mask_path, output_path, inpaint_radius, method):
    def progress_callback(progress):
        with video_tasks_lock:
            if task_id in video_tasks:
                video_tasks[task_id]["progress"] = progress

    try:
        watermark_remover.inpaint_video(
            video_path=source_path,
            mask_data=mask_path,
            output_path=output_path,
            inpaint_radius=inpaint_radius,
            method=method,
            progress_callback=progress_callback
        )
        with video_tasks_lock:
            video_tasks[task_id]["status"] = "success"
            video_tasks[task_id]["progress"] = 1.0
    except Exception as e:
        import traceback
        traceback.print_exc()
        with video_tasks_lock:
            video_tasks[task_id]["status"] = "failed"
            video_tasks[task_id]["error"] = str(e)
    finally:
        # Clean up the temporary mask image
        if os.path.exists(mask_path):
            try:
                os.remove(mask_path)
            except Exception:
                pass

@app.route("/api/process", methods=["POST"])
def api_process():
    data = request.json or {}
    filename = data.get("filename")
    mask_data = data.get("mask") # Base64 PNG image string from HTML Canvas
    inpaint_radius = int(data.get("inpaint_radius", 3))
    method = data.get("method", "TELEA")
    
    if not filename or not mask_data:
        return jsonify({"error": "Missing filename or mask data"}), 400
        
    source_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(source_path):
        return jsonify({"error": "Source file not found"}), 404
        
    # Decode the base64 mask image
    try:
        header, encoded = mask_data.split(",", 1)
        decoded_mask = base64.b64decode(encoded)
        nparr = np.frombuffer(decoded_mask, np.uint8)
        mask_img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        
        if mask_img is None:
            return jsonify({"error": "Failed to decode mask image"}), 400
            
        # Create a binary mask (grayscale, 255 for opaque drawn pixels, 0 for transparent)
        if len(mask_img.shape) == 3 and mask_img.shape[2] == 4:
            # Transparent canvas has data in the alpha channel
            alpha = mask_img[:, :, 3]
            _, binary_mask = cv2.threshold(alpha, 10, 255, cv2.THRESH_BINARY)
        elif len(mask_img.shape) == 3:
            # BGR fallback
            gray = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
            _, binary_mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        elif len(mask_img.shape) == 2:
            # Grayscale fallback
            _, binary_mask = cv2.threshold(mask_img, 10, 255, cv2.THRESH_BINARY)
        else:
            binary_mask = mask_img
            
        with open('debug_mask.log', 'a') as f:
            f.write(f"Mask shape: {mask_img.shape}, Non-zero pixels: {np.count_nonzero(binary_mask)}\n")
            
        # Save temporary mask image file
        mask_filename = f"mask_{uuid.uuid4()}.png"
        mask_path = os.path.join(app.config["UPLOAD_FOLDER"], mask_filename)
        cv2.imwrite(mask_path, binary_mask)
    except Exception as e:
        return jsonify({"error": f"Failed to parse mask data: {str(e)}"}), 400

    # Determine mode based on file type
    _, ext = os.path.splitext(filename)
    ext = ext.lower()
    
    image_exts = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
    video_exts = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    
    output_filename = f"processed_{filename}"
    output_path = os.path.join(app.config["UPLOAD_FOLDER"], output_filename)

    if ext in image_exts:
        try:
            watermark_remover.inpaint_image(
                image_path=source_path,
                mask_data=mask_path,
                output_path=output_path,
                inpaint_radius=inpaint_radius,
                method=method
            )
            # Cleanup mask
            if os.path.exists(mask_path):
                os.remove(mask_path)
                
            return jsonify({
                "status": "success",
                "output_url": f"/uploads/{output_filename}"
            })
        except Exception as e:
            if os.path.exists(mask_path):
                os.remove(mask_path)
            return jsonify({"error": f"Inpainting failed: {str(e)}"}), 500
            
    elif ext in video_exts:
        task_id = str(uuid.uuid4())
        with video_tasks_lock:
            video_tasks[task_id] = {
                "progress": 0.0,
                "status": "processing",
                "output_url": f"/uploads/{output_filename}",
                "error": None
            }
            
        # Launch background processing thread
        thread = threading.Thread(
            target=process_video_async,
            args=(task_id, source_path, mask_path, output_path, inpaint_radius, method)
        )
        thread.daemon = True
        thread.start()
        
        return jsonify({
            "status": "processing",
            "task_id": task_id
        })
    else:
        return jsonify({"error": "Unsupported file type"}), 400

@app.route("/api/progress/<task_id>", methods=["GET"])
def api_progress(task_id):
    with video_tasks_lock:
        task = video_tasks.get(task_id)
        if not task:
            return jsonify({"error": "Task not found"}), 404
        return jsonify(task)

if __name__ == "__main__":
    print("Starting Web Watermark Remover server...")
    print("Open http://localhost:5000 in your web browser.")
    app.run(host="127.0.0.1", port=5000, debug=True)
