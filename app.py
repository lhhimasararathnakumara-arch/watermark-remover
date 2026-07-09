import os
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
from PIL import Image, ImageTk, ImageDraw, ExifTags
import cv2
import numpy as np
import threading
import time

# Import our watermark removal core
import watermark_remover

# Set styling configurations
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class WatermarkRemoverApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("AI Image & Video Watermark Remover")
        self.geometry("1100x750")
        self.minimum_size = (900, 600)
        self.minsize(900, 600)

        # Core app state
        self.current_mode = "Image"  # "Image" or "Video"
        self.source_path = None
        self.original_image = None      # PIL Image of loaded image or current video frame
        self.displayed_image = None     # Resized PIL Image for display
        self.canvas_image_id = None     # Tkinter canvas image ID
        
        # Mask drawing variables
        self.mask_image = None          # PIL Image (L mode - black & white) for the mask
        self.mask_draw = None           # ImageDraw object for mask_image
        self.drawn_lines = []           # List of lines drawn: ((ox1, oy1), (ox2, oy2), original_brush_size)
        self.is_drawing = False
        
        # Canvas dimensions and offsets
        self.scale_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.last_ox = None
        self.last_oy = None
        self.last_cx = None
        self.last_cy = None
        
        # Video specific state
        self.video_cap = None
        self.video_total_frames = 0
        self.video_fps = 0
        self.video_width = 0
        self.video_height = 0
        self.current_frame_idx = 0
        self.is_processing = False

        self.create_widgets()
        self.bind_events()

    def create_widgets(self):
        # Configure grid layout (1 row, 2 columns)
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=0, minsize=260) # Sidebar
        self.grid_columnconfigure(1, weight=1)              # Main Content Area

        # =====================================================================
        # SIDEBAR PANEL
        # =====================================================================
        self.sidebar = ctk.CTkFrame(self, corner_radius=0, fg_color="#1a1c1e")
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        
        self.sidebar.grid_rowconfigure(0, weight=0)  # Title
        self.sidebar.grid_rowconfigure(1, weight=0)  # Mode Selector
        self.sidebar.grid_rowconfigure(2, weight=1)  # Controls Container
        self.sidebar.grid_rowconfigure(3, weight=0)  # Action Buttons

        # App Title
        self.logo_label = ctk.CTkLabel(
            self.sidebar, 
            text="AI REMOVER", 
            font=ctk.CTkFont(size=22, weight="bold", family="Outfit")
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(30, 20))

        # Mode Selection Segmented Button
        self.mode_selector = ctk.CTkSegmentedButton(
            self.sidebar,
            values=["Image Mode", "Video Mode"],
            command=self.change_mode,
            font=ctk.CTkFont(size=13, weight="bold")
        )
        self.mode_selector.grid(row=1, column=0, padx=20, pady=(0, 20), sticky="ew")
        self.mode_selector.set("Image Mode")

        # Controls Section Frame
        self.controls_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.controls_frame.grid(row=2, column=0, padx=20, pady=0, sticky="nsew")
        
        # Brush Size Slider
        self.brush_label = ctk.CTkLabel(self.controls_frame, text="Brush Size: 15 px", anchor="w")
        self.brush_label.pack(fill="x", pady=(10, 2))
        
        self.brush_slider = ctk.CTkSlider(self.controls_frame, from_=3, to=60, number_of_steps=57, command=self.update_brush_label)
        self.brush_slider.set(15)
        self.brush_slider.pack(fill="x", pady=(0, 15))

        # Inpaint Radius Slider
        self.radius_label = ctk.CTkLabel(self.controls_frame, text="Inpaint Blur Radius: 3 px", anchor="w")
        self.radius_label.pack(fill="x", pady=(10, 2))
        
        self.radius_slider = ctk.CTkSlider(self.controls_frame, from_=1, to=15, number_of_steps=14, command=self.update_radius_label)
        self.radius_slider.set(3)
        self.radius_slider.pack(fill="x", pady=(0, 15))

        # Inpainting Method Choice
        self.method_label = ctk.CTkLabel(self.controls_frame, text="Inpainting Method:", anchor="w")
        self.method_label.pack(fill="x", pady=(10, 2))
        
        self.method_menu = ctk.CTkOptionMenu(self.controls_frame, values=["TELEA (Fast / Linear)", "NS (Navier-Stokes / Smooth)"])
        self.method_menu.set("TELEA (Fast / Linear)")
        self.method_menu.pack(fill="x", pady=(0, 20))

        # Clear Mask Button
        self.clear_btn = ctk.CTkButton(
            self.controls_frame, 
            text="Clear Mask", 
            fg_color="#3e444a", 
            hover_color="#4f565d",
            command=self.clear_mask
        )
        self.clear_btn.pack(fill="x", pady=(10, 10))

        # Gemini API Key Field
        self.api_key_label = ctk.CTkLabel(self.controls_frame, text="Gemini API Key (Optional):", anchor="w")
        self.api_key_label.pack(fill="x", pady=(5, 2))
        
        self.api_key_entry = ctk.CTkEntry(self.controls_frame, placeholder_text="Enter key...", show="*")
        # Try to restore from environment variable if set
        if os.environ.get("GEMINI_API_KEY"):
            self.api_key_entry.insert(0, os.environ.get("GEMINI_API_KEY"))
        self.api_key_entry.pack(fill="x", pady=(0, 10))

        # Auto Detect Button
        self.detect_btn = ctk.CTkButton(
            self.controls_frame,
            text="Auto Detect",
            fg_color="#17a2b8",
            hover_color="#138496",
            command=self.auto_detect
        )
        self.detect_btn.pack(fill="x", pady=(0, 10))

        # Action Buttons Container (Stuck to bottom of sidebar)
        self.actions_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.actions_frame.grid(row=3, column=0, padx=20, pady=25, sticky="ew")

        # Process Button
        self.process_btn = ctk.CTkButton(
            self.actions_frame, 
            text="Remove Watermark", 
            height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self.process_media
        )
        self.process_btn.pack(fill="x", pady=(0, 10))

        # Save Button (Disabled until processed)
        self.save_btn = ctk.CTkButton(
            self.actions_frame, 
            text="Save File", 
            state="disabled",
            height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#28a745",
            hover_color="#218838",
            command=self.save_output
        )
        self.save_btn.pack(fill="x")

        # =====================================================================
        # MAIN PANEL
        # =====================================================================
        self.main_panel = ctk.CTkFrame(self, corner_radius=0, fg_color="#121314")
        self.main_panel.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)
        
        self.main_panel.grid_rowconfigure(0, weight=0)  # Top Bar
        self.main_panel.grid_rowconfigure(1, weight=1)  # Canvas Area
        self.main_panel.grid_rowconfigure(2, weight=0)  # Video Timeline
        self.main_panel.grid_rowconfigure(3, weight=0)  # Progress & Console

        # Top Bar
        self.top_bar = ctk.CTkFrame(self.main_panel, fg_color="transparent")
        self.top_bar.grid(row=0, column=0, padx=20, pady=(15, 5), sticky="ew")
        
        self.title_label = ctk.CTkLabel(
            self.top_bar, 
            text="Image Watermark Remover", 
            font=ctk.CTkFont(size=18, weight="bold")
        )
        self.title_label.pack(side="left", pady=5)

        self.import_btn = ctk.CTkButton(
            self.top_bar, 
            text="Import File", 
            command=self.import_file
        )
        self.import_btn.pack(side="right", pady=5)

        # Working Canvas Area Container
        self.canvas_container = ctk.CTkFrame(self.main_panel, fg_color="#0a0a0b", border_width=1, border_color="#2a2d30")
        self.canvas_container.grid(row=1, column=0, padx=20, pady=10, sticky="nsew")
        self.canvas_container.grid_rowconfigure(0, weight=1)
        self.canvas_container.grid_columnconfigure(0, weight=1)

        # Interactive Canvas
        self.canvas = tk.Canvas(
            self.canvas_container, 
            bg="#0a0a0b", 
            bd=0, 
            highlightthickness=0, 
            cursor="cross"
        )
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)

        # Initial Drop/Click Message on Canvas
        self.canvas.create_text(
            300, 200, 
            text="Click 'Import File' to start", 
            fill="#6c757d", 
            font=("Outfit", 16, "bold"),
            tags="placeholder"
        )

        # Video Timeline Frame (Hidden in Image Mode)
        self.video_timeline = ctk.CTkFrame(self.main_panel, fg_color="transparent")
        # Gridded dynamically

        self.timeline_slider = ctk.CTkSlider(self.video_timeline, from_=0, to=100, number_of_steps=100, command=self.scrub_video)
        self.timeline_slider.set(0)
        self.timeline_slider.pack(fill="x", side="left", expand=True, padx=(0, 10))

        self.time_label = ctk.CTkLabel(self.video_timeline, text="0 / 0 frames", font=ctk.CTkFont(size=12))
        self.time_label.pack(side="right")

        # Progress and Logs Console
        self.console_frame = ctk.CTkFrame(self.main_panel, fg_color="transparent")
        self.console_frame.grid(row=3, column=0, padx=20, pady=(5, 15), sticky="ew")

        # Progress bar
        self.progress_bar = ctk.CTkProgressBar(self.console_frame, height=8)
        self.progress_bar.set(0)
        self.progress_bar.pack(fill="x", pady=(0, 10))
        self.progress_bar.pack_forget()  # Hidden by default

        # Log label
        self.log_label = ctk.CTkLabel(
            self.console_frame, 
            text="Ready. Please load an image or video.", 
            text_color="#6c757d",
            anchor="w",
            font=ctk.CTkFont(size=12)
        )
        self.log_label.pack(fill="x")

        # Temporary processed output holder
        self.processed_temp_path = None

    # =====================================================================
    # EVENTS & UI INTERACTION
    # =====================================================================
    def bind_events(self):
        # Canvas mouse drawing bindings
        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<B1-Motion>", self.draw_mask)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drawing)
        
        # Window resize event to adjust canvas image
        self.canvas.bind("<Configure>", self.on_canvas_resize)

    def change_mode(self, val):
        self.clear_mask()
        self.save_btn.configure(state="disabled")
        
        if val == "Image Mode":
            self.current_mode = "Image"
            self.title_label.configure(text="Image Watermark Remover")
            self.video_timeline.grid_forget()
            self.log_label.configure(text="Switched to Image Mode. Load an image to start.")
        else:
            self.current_mode = "Video"
            self.title_label.configure(text="Video Watermark Remover")
            self.video_timeline.grid(row=2, column=0, padx=20, pady=5, sticky="ew")
            self.log_label.configure(text="Switched to Video Mode. Load a video to start.")
            
        # Clear variables
        self.source_path = None
        self.original_image = None
        self.displayed_image = None
        self.clean_temp_files()
        
        # Close video capture if any
        if self.video_cap:
            self.video_cap.release()
            self.video_cap = None
            
        self.reset_canvas()

    def update_brush_label(self, val):
        self.brush_label.configure(text=f"Brush Size: {int(val)} px")

    def update_radius_label(self, val):
        self.radius_label.configure(text=f"Inpaint Blur Radius: {int(val)} px")

    def log(self, text, color="#6c757d"):
        self.log_label.configure(text=text, text_color=color)
        self.update_idletasks()

    # =====================================================================
    # FILE MANAGEMENT
    # =====================================================================
    def import_file(self):
        if self.current_mode == "Image":
            file_types = [("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tiff")]
        else:
            file_types = [("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv")]

        path = filedialog.askopenfilename(title="Select Source File", filetypes=file_types)
        if not path:
            return

        self.source_path = path
        self.save_btn.configure(state="disabled")
        self.clean_temp_files()
        self.clear_mask()
        
        self.log(f"Importing {os.path.basename(path)}...", "#007bff")

        if self.current_mode == "Image":
            try:
                # Load with PIL to support rotation exif tags
                img = Image.open(path)
                # Auto rotate image based on EXIF tag if present
                try:
                    for orientation in ExifTags.TAGS.keys():
                        if ExifTags.TAGS[orientation] == 'Orientation':
                            break
                    exif = dict(img._getexif().items())
                    if exif[orientation] == 3:
                        img = img.rotate(180, expand=True)
                    elif exif[orientation] == 6:
                        img = img.rotate(270, expand=True)
                    elif exif[orientation] == 8:
                        img = img.rotate(90, expand=True)
                except Exception:
                    pass  # No EXIF or error
                
                self.original_image = img.convert("RGB")
                
                # Initialize mask image with matching dimensions, filled with black
                self.mask_image = Image.new("L", self.original_image.size, 0)
                self.mask_draw = ImageDraw.Draw(self.mask_image)
                
                self.redraw_canvas()
                self.log(f"Loaded Image: {os.path.basename(path)} ({img.width}x{img.height})", "#28a745")
            except Exception as e:
                self.log(f"Failed to load image: {str(e)}", "#dc3545")
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")
        else:
            # Video loading
            try:
                if self.video_cap:
                    self.video_cap.release()
                
                self.video_cap = cv2.VideoCapture(path)
                if not self.video_cap.isOpened():
                    raise ValueError("Could not open video file.")
                
                self.video_total_frames = int(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.video_fps = self.video_cap.get(cv2.CAP_PROP_FPS)
                self.video_width = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.video_height = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self.current_frame_idx = 0
                
                # Initialize mask image with matching dimensions, filled with black
                self.mask_image = Image.new("L", (self.video_width, self.video_height), 0)
                self.mask_draw = ImageDraw.Draw(self.mask_image)
                
                # Update slider
                self.timeline_slider.configure(to=self.video_total_frames - 1, number_of_steps=self.video_total_frames - 1)
                self.timeline_slider.set(0)
                
                # Load first frame
                self.load_video_frame(0)
                self.log(f"Loaded Video: {os.path.basename(path)} ({self.video_width}x{self.video_height}, {self.video_fps} FPS)", "#28a745")
            except Exception as e:
                self.log(f"Failed to load video: {str(e)}", "#dc3545")
                messagebox.showerror("Error", f"Failed to load video: {str(e)}")

    def load_video_frame(self, frame_num):
        if not self.video_cap:
            return
            
        self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = self.video_cap.read()
        if ret:
            # Convert BGR (OpenCV) to RGB (PIL)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.original_image = Image.fromarray(frame_rgb)
            self.current_frame_idx = frame_num
            self.time_label.configure(text=f"{frame_num + 1} / {self.video_total_frames} frames")
            self.redraw_canvas()

    def scrub_video(self, val):
        frame_num = int(val)
        if frame_num != self.current_frame_idx:
            self.load_video_frame(frame_num)

    # =====================================================================
    # CANVAS DRAWING & RENDER ENGINE
    # =====================================================================
    def reset_canvas(self):
        self.canvas.delete("all")
        self.canvas.create_text(
            self.canvas.winfo_width() // 2 if self.canvas.winfo_width() > 10 else 300,
            self.canvas.winfo_height() // 2 if self.canvas.winfo_height() > 10 else 200,
            text=f"Click 'Import File' to load {self.current_mode.lower()}",
            fill="#6c757d",
            font=("Outfit", 14, "bold"),
            tags="placeholder"
        )
        self.canvas_image_id = None

    def on_canvas_resize(self, event):
        # Only redraw if we have loaded an image
        if self.original_image:
            # Short delay to prevent heavy redraw lag on resize
            self.after(50, self.redraw_canvas)
        else:
            self.reset_canvas()

    def redraw_canvas(self):
        if not self.original_image:
            return

        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w <= 1 or canvas_h <= 1:
            return

        img_w, img_h = self.original_image.size

        # Fit image while keeping aspect ratio
        scale = min(canvas_w / img_w, canvas_h / img_h)
        self.scale_factor = scale
        
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        # Center offsets
        self.offset_x = (canvas_w - new_w) // 2
        self.offset_y = (canvas_h - new_h) // 2

        # Create copy of current base image
        composite_image = self.original_image.copy()

        # Overlay the mask visually in semi-transparent red/magenta
        if self.mask_image:
            # Create a red semi-transparent overlay where the mask is positive (white)
            overlay = Image.new("RGB", composite_image.size, (255, 0, 128))
            composite_image = Image.composite(overlay, composite_image, self.mask_image)

        # Resize for canvas display
        self.displayed_image = composite_image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        self.photo_image = ImageTk.PhotoImage(self.displayed_image)

        self.canvas.delete("all")
        self.canvas_image_id = self.canvas.create_image(
            self.offset_x, self.offset_y, 
            image=self.photo_image, 
            anchor="nw"
        )

    def start_drawing(self, event):
        if not self.original_image or self.is_processing:
            return
        
        self.is_drawing = True
        
        # Get canvas coords
        cx, cy = event.x, event.y
        # Map to original image coords
        ox, oy = self.canvas_to_image_coords(cx, cy)
        
        self.last_cx, self.last_cy = cx, cy
        self.last_ox, self.last_oy = ox, oy

    def draw_mask(self, event):
        if not self.is_drawing or not self.original_image:
            return

        cx, cy = event.x, event.y
        ox, oy = self.canvas_to_image_coords(cx, cy)

        # Read settings
        brush_size = self.brush_slider.get()
        
        # Draw on the high-res in-memory mask image
        # Brush size is scaled up to original resolution
        orig_brush_size = max(1, int(brush_size / self.scale_factor))
        self.mask_draw.line(
            [(self.last_ox, self.last_oy), (ox, oy)], 
            fill=255, 
            width=orig_brush_size,
            joint="round"
        )
        # Add circle at endpoint for smoother strokes
        self.mask_draw.ellipse(
            [ox - orig_brush_size//2, oy - orig_brush_size//2, ox + orig_brush_size//2, oy + orig_brush_size//2],
            fill=255
        )

        # Keep track of drawing history for potential redraws/undo
        self.drawn_lines.append(((self.last_ox, self.last_oy), (ox, oy), orig_brush_size))

        # Update last points
        self.last_cx, self.last_cy = cx, cy
        self.last_ox, self.last_oy = ox, oy

        # Visually update canvas with simple lines for performance (prevents sluggishness during drawing)
        self.canvas.create_line(
            self.last_cx, self.last_cy, cx, cy, 
            fill="#ff0080", 
            width=brush_size, 
            capstyle="round", 
            joinstyle="round"
        )

    def stop_drawing(self, event):
        self.is_drawing = False
        # Redraw composite image once drawing completes to clean up canvas rendering artefacts
        self.redraw_canvas()

    def canvas_to_image_coords(self, cx, cy):
        """Maps canvas screen coordinate (cx, cy) to original source coordinate (ox, oy)."""
        img_w, img_h = self.original_image.size
        
        # Align within bounds
        tx = cx - self.offset_x
        ty = cy - self.offset_y
        
        ox = int(tx / self.scale_factor)
        oy = int(ty / self.scale_factor)
        
        # Clamp to bounds
        ox = max(0, min(img_w - 1, ox))
        oy = max(0, min(img_h - 1, oy))
        
        return ox, oy

    def clear_mask(self):
        if self.original_image:
            self.mask_image = Image.new("L", self.original_image.size, 0)
            self.mask_draw = ImageDraw.Draw(self.mask_image)
            self.drawn_lines.clear()
            self.redraw_canvas()
            self.log("Mask cleared. Draw on the media to select watermark area.")

    def auto_detect(self):
        if not self.source_path or not self.original_image:
            messagebox.showwarning("Warning", "Please load an image or video file first.")
            return

        self.log("Auto-detecting watermark...", "#007bff")
        
        # Save temporary image file for detection
        temp_dir = tempfile.gettempdir()
        temp_img_path = os.path.join(temp_dir, "temp_detect.png")
        
        # Save current loaded frame/image as a temporary file
        self.original_image.save(temp_img_path)
        
        api_key = self.api_key_entry.get().strip() or os.environ.get("GEMINI_API_KEY")
        
        # Disable detect button
        self.detect_btn.configure(state="disabled", text="Detecting...")
        
        # Run detection in a background thread to keep GUI responsive
        def detect_task():
            try:
                if api_key:
                    mask_np = watermark_remover.gemini_detect_mask(temp_img_path, api_key)
                else:
                    mask_np = watermark_remover.auto_detect_mask(temp_img_path)
                
                # Update in-memory mask image (L mode PIL Image)
                detected_mask_pil = Image.fromarray(mask_np).convert("L")
                
                self.mask_image = detected_mask_pil
                self.mask_draw = ImageDraw.Draw(self.mask_image)
                
                # Cleanup temp file
                if os.path.exists(temp_img_path):
                    try:
                        os.remove(temp_img_path)
                    except Exception:
                        pass
                    
                self.after(0, self.on_detect_success)
            except Exception as e:
                self.after(0, self.on_detect_failed, str(e))
                
        threading.Thread(target=detect_task, daemon=True).start()

    def on_detect_success(self):
        self.detect_btn.configure(state="normal", text="Auto Detect")
        self.redraw_canvas()
        self.log("Watermark detected successfully!", "#28a745")

    def on_detect_failed(self, error_msg):
        self.detect_btn.configure(state="normal", text="Auto Detect")
        self.log(f"Auto-detect failed: {error_msg}", "#dc3545")
        messagebox.showerror("Error", f"Auto-detection failed: {error_msg}")

    # =====================================================================
    # PROCESSING & SAVE ENGINE
    # =====================================================================
    def process_media(self):
        if not self.source_path:
            messagebox.showwarning("Warning", "Please load an image or video file first.")
            return

        # Check if mask is empty
        # Convert mask to numpy to verify if any pixel is set
        mask_np = np.array(self.mask_image)
        if not np.any(mask_np > 0):
            messagebox.showwarning("Warning", "Please draw a mask over the watermark region on the image/video.")
            return

        self.is_processing = True
        self.process_btn.configure(state="disabled")
        self.import_btn.configure(state="disabled")
        self.mode_selector.configure(state="disabled")
        self.clear_btn.configure(state="disabled")
        
        inpaint_radius = int(self.radius_slider.get())
        method_str = "TELEA" if "TELEA" in self.method_menu.get() else "NS"
        
        # Start processing thread
        if self.current_mode == "Image":
            thread = threading.Thread(
                target=self.process_image_async, 
                args=(self.source_path, mask_np, inpaint_radius, method_str)
            )
        else:
            thread = threading.Thread(
                target=self.process_video_async, 
                args=(self.source_path, mask_np, inpaint_radius, method_str)
            )
        thread.daemon = True
        thread.start()

    def process_image_async(self, source_path, mask_np, radius, method):
        self.log("Processing image inpainting...", "#007bff")
        
        # Create temp file output
        temp_dir = tempfile.gettempdir()
        temp_out = os.path.join(temp_dir, next(tempfile._get_candidate_names()) + ".png")
        
        try:
            watermark_remover.inpaint_image(source_path, mask_np, temp_out, radius, method)
            
            # Load processed image to display
            self.processed_temp_path = temp_out
            self.original_image = Image.open(temp_out).convert("RGB")
            
            # Clear mask on UI
            self.mask_image = Image.new("L", self.original_image.size, 0)
            self.mask_draw = ImageDraw.Draw(self.mask_image)
            self.drawn_lines.clear()
            
            # Show completed state
            self.after(0, self.on_processing_success, "Image watermark removed! Press 'Save File' to export.")
        except Exception as e:
            self.after(0, self.on_processing_failed, str(e))

    def process_video_async(self, source_path, mask_np, radius, method):
        self.after(0, self.show_progress_bar, True)
        self.log("Processing video... This may take some time depending on video length.", "#007bff")
        
        temp_dir = tempfile.gettempdir()
        temp_out = os.path.join(temp_dir, next(tempfile._get_candidate_names()) + ".mp4")
        
        def update_progress(percent):
            self.after(0, self.progress_bar.set, percent)
            self.after(0, self.log, f"Processing video: {int(percent * 100)}% complete...", "#007bff")

        try:
            watermark_remover.inpaint_video(
                source_path, 
                mask_np, 
                temp_out, 
                inpaint_radius=radius, 
                method=method, 
                progress_callback=update_progress
            )
            
            self.processed_temp_path = temp_out
            self.after(0, self.on_processing_success, "Video watermark removed! Press 'Save File' to export.")
        except Exception as e:
            self.after(0, self.on_processing_failed, str(e))

    def show_progress_bar(self, show):
        if show:
            self.progress_bar.pack(fill="x", pady=(0, 10))
            self.progress_bar.set(0)
        else:
            self.progress_bar.pack_forget()

    def on_processing_success(self, message):
        self.is_processing = False
        self.show_progress_bar(False)
        self.process_btn.configure(state="normal")
        self.import_btn.configure(state="normal")
        self.mode_selector.configure(state="normal")
        self.clear_btn.configure(state="normal")
        self.save_btn.configure(state="normal")
        
        self.redraw_canvas()
        self.log(message, "#28a745")
        messagebox.showinfo("Success", "Watermark removal process completed successfully!")

    def on_processing_failed(self, err_msg):
        self.is_processing = False
        self.show_progress_bar(False)
        self.process_btn.configure(state="normal")
        self.import_btn.configure(state="normal")
        self.mode_selector.configure(state="normal")
        self.clear_btn.configure(state="normal")
        self.save_btn.configure(state="disabled")
        
        self.log(f"Error occurred: {err_msg}", "#dc3545")
        messagebox.showerror("Error", f"An error occurred during processing:\n{err_msg}")

    def save_output(self):
        if not self.processed_temp_path or not os.path.exists(self.processed_temp_path):
            messagebox.showerror("Error", "No processed output available to save.")
            return

        if self.current_mode == "Image":
            file_types = [("PNG image", "*.png"), ("JPEG image", "*.jpg")]
            default_ext = ".png"
        else:
            file_types = [("MP4 Video", "*.mp4")]
            default_ext = ".mp4"

        save_path = filedialog.asksaveasfilename(
            title="Save Output File", 
            filetypes=file_types, 
            defaultextension=default_ext,
            initialfile="watermark_removed" + default_ext
        )
        if not save_path:
            return

        try:
            # Copy temp file to destination
            import shutil
            shutil.copy2(self.processed_temp_path, save_path)
            self.log(f"File saved successfully: {os.path.basename(save_path)}", "#28a745")
            messagebox.showinfo("Saved", f"File saved successfully to:\n{save_path}")
        except Exception as e:
            self.log(f"Failed to save file: {str(e)}", "#dc3545")
            messagebox.showerror("Error", f"Failed to save file:\n{str(e)}")

    def clean_temp_files(self):
        if self.processed_temp_path and os.path.exists(self.processed_temp_path):
            try:
                os.remove(self.processed_temp_path)
            except Exception:
                pass
        self.processed_temp_path = None

    def destroy(self):
        # Clean up video captures and temporary files on close
        if self.video_cap:
            self.video_cap.release()
        self.clean_temp_files()
        super().destroy()

if __name__ == "__main__":
    app = WatermarkRemoverApp()
    app.mainloop()
