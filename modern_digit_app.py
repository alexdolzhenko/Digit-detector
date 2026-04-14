import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageOps
import numpy as np
import tensorflow as tf
import cv2
import os
import json
import time
from datetime import datetime
import sys

# --- Configuration ---
MODEL_PATH = 'mnist_model.h5'
HISTORY_FILE = 'history.json'
HISTORY_IMG_DIR = 'history_images'
IMG_SIZE = 28

# --- Theme Configuration (Purple/Dark) ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

THEME = {
    "bg": "#1a1a2e",  # Deep dark blue/black background
    "card_bg": "#252540",  # Lighter card background
    "accent": "#7C3AED",  # Purple accent
    "accent_hover": "#6D28D9",  # Darker purple for hover
    "text": "#E2E8F0",  # Light text
    "text_sec": "#94A3B8",  # Secondary text
    "success": "#10B981",  # Green for boxes
    "badge_deep": "#C026D3",  # Pink/Purple for Deep Scan
    "badge_std": "#3B82F6"  # Blue for Standard
}


def resource_path(relative_path):
    """Get absolute path to resource, works for dev and for PyInstaller."""
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


class ModernDigitApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Neural Digit Detective")
        self.geometry("1100x850")

        # Setup Gradient Background
        self.create_gradient_background()

        # Setup History storage
        if not os.path.exists(HISTORY_IMG_DIR):
            os.makedirs(HISTORY_IMG_DIR)

        self.history_data = self.load_history()

        # Load Model
        self.model = self.load_model()

        # Layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Tab View (Transparent to show gradient)
        self.tab_view = ctk.CTkTabview(self, fg_color="transparent", corner_radius=20,
                                       segmented_button_fg_color=THEME["card_bg"],
                                       segmented_button_selected_color=THEME["accent"],
                                       segmented_button_unselected_color=THEME["bg"],
                                       text_color=THEME["text"],
                                       height=70)
        self.tab_view.grid(row=0, column=0, sticky="nsew", padx=25, pady=25)

        self.tab_view.add("Detector")
        self.tab_view.add("History")

        self.setup_detector_tab()
        self.setup_history_tab()

    def create_gradient_background(self):
        """Creates a smooth vertical gradient background."""
        # Dimensions (Use screen size to ensure coverage)
        width = 1920
        height = 1080

        # Colors: Top (#1a1a2e) -> Bottom (#4a148c - Deep Purple)
        c1 = (26, 26, 46)
        c2 = (74, 20, 140)

        # Create gradient array efficiently
        base = np.zeros((height, width, 3), dtype=np.uint8)

        # Generate gradient column
        gradient = np.linspace(c1, c2, height)

        # Broadcast to full image width
        for i in range(3):
            base[:, :, i] = np.tile(gradient[:, i].reshape(-1, 1), (1, width))

        img = Image.fromarray(base)
        self.bg_image = ctk.CTkImage(light_image=img, dark_image=img, size=(width, height))

        self.bg_label = ctk.CTkLabel(self, image=self.bg_image, text="")
        self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)
        self.bg_label.lower()  # Ensure it sits behind everything

    def load_model(self):
        path = resource_path(MODEL_PATH)
        if not os.path.exists(path):
            messagebox.showerror("Error", f"Model not found at {path}.\nPlease run train_model.py first.")
            self.destroy()
            return None
        try:
            return tf.keras.models.load_model(path)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")
            return None

    def load_history(self):
        if os.path.exists(HISTORY_FILE):
            try:
                with open(HISTORY_FILE, 'r') as f:
                    return json.load(f)
            except:
                return []
        return []

    def save_history(self, image_filename, detected_numbers, scan_type):
        entry = {
            "timestamp": time.time(),
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "image": image_filename,
            "result": detected_numbers,
            "type": scan_type
        }
        self.history_data.insert(0, entry)  # Add to top
        with open(HISTORY_FILE, 'w') as f:
            json.dump(self.history_data, f)

        self.refresh_history_ui()

    # ---------------- UI SETUP ---------------- #

    def setup_detector_tab(self):
        tab = self.tab_view.tab("Detector")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        # Header
        header = ctk.CTkLabel(tab, text="Upload an image to start detecting",
                              font=("Segoe UI", 24, "bold"), text_color=THEME["text"])
        header.grid(row=0, column=0, pady=(20, 10))

        # Image Display Area
        self.image_frame = ctk.CTkFrame(tab, fg_color=THEME["bg"], corner_radius=20, border_width=2,
                                        border_color=THEME["card_bg"])
        self.image_frame.grid(row=1, column=0, sticky="nsew", padx=40, pady=10)
        self.image_frame.grid_columnconfigure(0, weight=1)
        self.image_frame.grid_rowconfigure(0, weight=1)

        self.image_label = ctk.CTkLabel(self.image_frame, text="No Image Selected",
                                        font=("Segoe UI", 18), text_color=THEME["text_sec"])
        self.image_label.grid(row=0, column=0)

        # Controls Area
        controls = ctk.CTkFrame(tab, fg_color="transparent")
        controls.grid(row=2, column=0, pady=20)

        self.btn_upload = ctk.CTkButton(controls, text="Select Image", command=self.upload_image,
                                        width=160, height=50, corner_radius=12,
                                        fg_color=THEME["card_bg"], hover_color="#303050",
                                        font=("Segoe UI", 15, "bold"))
        self.btn_upload.pack(side="left", padx=15)

        # Deep Scan Switch
        self.deep_scan_var = ctk.BooleanVar(value=False)
        self.switch_deep = ctk.CTkSwitch(controls, text="Deep Scan", variable=self.deep_scan_var,
                                         progress_color=THEME["accent"],
                                         font=("Segoe UI", 14), button_color="white", button_hover_color="#EEE")
        self.switch_deep.pack(side="left", padx=25)

        self.btn_detect = ctk.CTkButton(controls, text="Run Detection", command=self.run_detection,
                                        width=160, height=50, corner_radius=12,
                                        fg_color=THEME["accent"], hover_color=THEME["accent_hover"],
                                        font=("Segoe UI", 15, "bold"), state="disabled")
        self.btn_detect.pack(side="left", padx=15)

        # Progress Bar (Styled)
        self.progress_bar = ctk.CTkProgressBar(tab, orientation="horizontal",
                                               width=500, height=8,
                                               progress_color=THEME["success"], fg_color=THEME["card_bg"])
        self.progress_bar.set(0)
        self.progress_bar.grid(row=3, column=0, pady=(15, 10))

        # Result Display
        self.result_var = tk.StringVar(value="")
        self.result_label_ui = ctk.CTkLabel(tab, textvariable=self.result_var,
                                            font=("Segoe UI", 28, "bold"), text_color=THEME["accent"],
                                            wraplength=900)
        self.result_label_ui.grid(row=4, column=0, pady=(0, 30))

        self.current_cv_image = None
        self.current_pil_image = None

    def setup_history_tab(self):
        tab = self.tab_view.tab("History")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        self.history_scroll = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        self.history_scroll.grid(row=0, column=0, sticky="nsew", padx=15, pady=15)

        self.refresh_history_ui()

    def refresh_history_ui(self):
        for widget in self.history_scroll.winfo_children():
            widget.destroy()

        if not self.history_data:
            ctk.CTkLabel(self.history_scroll, text="No detection history found.",
                         font=("Segoe UI", 16), text_color=THEME["text_sec"]).pack(pady=40)
            return

        for item in self.history_data:
            self.create_history_card(item)

    def create_history_card(self, item):
        # Card Container
        card = ctk.CTkFrame(self.history_scroll, fg_color=THEME["card_bg"], corner_radius=15,
                            border_width=1, border_color="#353550")
        card.pack(fill="x", pady=8, padx=5)

        # Left Side: Info
        info_frame = ctk.CTkFrame(card, fg_color="transparent")
        info_frame.pack(side="left", padx=20, pady=15, fill="both", expand=True)

        # Row 1: Date + Badge
        header_row = ctk.CTkFrame(info_frame, fg_color="transparent")
        header_row.pack(anchor="w", fill="x")

        date_lbl = ctk.CTkLabel(header_row, text=item['date'], font=("Segoe UI", 12), text_color=THEME["text_sec"])
        date_lbl.pack(side="left")

        # Scan Type Badge
        scan_type = item.get("type", "Standard")
        badge_color = THEME["badge_deep"] if scan_type == "Deep Scan" else THEME["badge_std"]

        badge = ctk.CTkLabel(header_row, text=f" {scan_type} ", fg_color=badge_color,
                             text_color="white", corner_radius=8, font=("Segoe UI", 10, "bold"), height=20)
        badge.pack(side="left", padx=10)

        # Row 2: Result
        res_text = item['result']
        if len(res_text) > 45: res_text = res_text[:45] + "..."
        ctk.CTkLabel(info_frame, text=f"Result: {res_text}", font=("Segoe UI", 20, "bold"), text_color="white").pack(
            anchor="w", pady=(5, 0))

        # Right Side: Image Thumbnail
        img_path = os.path.join(HISTORY_IMG_DIR, item['image'])
        if os.path.exists(img_path):
            try:
                pil_img = Image.open(img_path)
                # Proper aspect ratio thumbnail
                pil_img.thumbnail((80, 80))
                # Create a square background for thumbnail uniformity
                thumb_bg = Image.new('RGBA', (80, 80), (0, 0, 0, 0))
                offset = ((80 - pil_img.width) // 2, (80 - pil_img.height) // 2)
                thumb_bg.paste(pil_img, offset)

                ctk_img = ctk.CTkImage(light_image=thumb_bg, dark_image=thumb_bg, size=(80, 80))
                img_lbl = ctk.CTkLabel(card, image=ctk_img, text="", corner_radius=8)
                img_lbl.pack(side="right", padx=20)
            except:
                pass

    # ---------------- LOGIC ---------------- #

    def upload_image(self):
        filepath = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg;*.jpeg")])
        if not filepath:
            return

        self.current_cv_image = cv2.imread(filepath)
        if self.current_cv_image is None:
            messagebox.showerror("Error", "Could not load image.")
            return

        self.display_image(self.current_cv_image)
        self.btn_detect.configure(state="normal")
        self.result_var.set("")
        self.progress_bar.set(0)

    def display_image(self, cv_img):
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)

        frame_width = self.image_frame.winfo_width()
        frame_height = self.image_frame.winfo_height()

        # Fallback if frame hasn't drawn yet
        if frame_width < 50: frame_width = 800
        if frame_height < 50: frame_height = 500

        img_ratio = pil_img.width / pil_img.height
        frame_ratio = frame_width / frame_height

        if img_ratio > frame_ratio:
            new_width = frame_width
            new_height = int(frame_width / img_ratio)
        else:
            new_height = frame_height
            new_width = int(frame_height * img_ratio)

        pil_img = pil_img.resize((int(new_width * 0.95), int(new_height * 0.95)), Image.Resampling.LANCZOS)

        self.tk_image = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=pil_img.size)
        self.image_label.configure(image=self.tk_image, text="")

    def sort_contours_grid(self, boxes):
        if not boxes: return []

        # Sort by Y coordinate first
        boxes.sort(key=lambda b: b[1])

        rows = []
        current_row = []
        last_y = -1
        row_threshold = 40  # Pixel threshold to consider boxes as being on the same line

        for box in boxes:
            y = box[1]
            if last_y == -1 or abs(y - last_y) < row_threshold:
                current_row.append(box)
            else:
                # Row finished, sort it by X and add to rows
                current_row.sort(key=lambda b: b[0])
                rows.append(current_row)
                current_row = [box]
            last_y = y

        if current_row:
            current_row.sort(key=lambda b: b[0])
            rows.append(current_row)

        return [b for row in rows for b in row]

    def run_detection(self):
        if self.current_cv_image is None:
            return

        self.progress_bar.set(0)
        self.update_idletasks()

        # --- Deep Scan Logic ---
        is_deep_scan = self.deep_scan_var.get()
        confidence_threshold = 0.40 if is_deep_scan else 0.60
        scan_type_str = "Deep Scan" if is_deep_scan else "Standard"

        processed_img = self.current_cv_image.copy()
        gray = cv2.cvtColor(processed_img, cv2.COLOR_BGR2GRAY)

        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        avg_brightness = np.mean(gray)
        if avg_brightness > 127:
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY_INV, 11, 2)
        else:
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 11, 2)

        if is_deep_scan:
            kernel = np.ones((2, 2), np.uint8)
            thresh = cv2.dilate(thresh, kernel, iterations=1)

        contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        img_area = processed_img.shape[0] * processed_img.shape[1]
        valid_boxes = []

        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h

            if area < 80 or area > (img_area * 0.90): continue

            aspect_ratio = w / float(h)
            if aspect_ratio > 1.5: continue
            if aspect_ratio < 0.2: continue

            valid_boxes.append((x, y, w, h))

        final_boxes = []
        for i, boxA in enumerate(valid_boxes):
            is_inside = False
            for j, boxB in enumerate(valid_boxes):
                if i == j: continue
                if (boxA[0] >= boxB[0] and boxA[1] >= boxB[1] and
                        (boxA[0] + boxA[2]) <= (boxB[0] + boxB[2]) and
                        (boxA[1] + boxA[3]) <= (boxB[1] + boxB[3])):
                    is_inside = True
                    break
            if not is_inside:
                final_boxes.append(boxA)

        sorted_boxes = self.sort_contours_grid(final_boxes)
        total_boxes = len(sorted_boxes)

        detected_results = []

        for i, (x, y, w, h) in enumerate(sorted_boxes):

            progress = (i + 1) / total_boxes if total_boxes > 0 else 0
            self.progress_bar.set(progress)
            self.update_idletasks()

            roi = thresh[y:y + h, x:x + w]

            height, width = roi.shape
            if height > width:
                ratio = 20.0 / height
                new_h = 20
                new_w = int(width * ratio)
            else:
                ratio = 20.0 / width
                new_w = 20
                new_h = int(height * ratio)

            try:
                roi_resized = cv2.resize(roi, (new_w, new_h))
            except:
                continue

            padded_digit = np.zeros((28, 28), dtype=np.uint8)
            pad_y = (28 - new_h) // 2
            pad_x = (28 - new_w) // 2
            padded_digit[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = roi_resized

            input_data = padded_digit.astype('float32') / 255.0
            input_data = input_data.reshape(1, 28, 28, 1)

            pred = self.model.predict(input_data, verbose=0)
            digit = np.argmax(pred)
            confidence = np.max(pred)

            if confidence > confidence_threshold:
                detected_results.append({
                    "val": str(digit),
                    "x": x, "y": y, "w": w
                })

                cv2.rectangle(processed_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(processed_img, str(digit), (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        final_string_parts = []
        if detected_results:
            current_num = detected_results[0]["val"]
            last_x_end = detected_results[0]["x"] + detected_results[0]["w"]
            last_y = detected_results[0]["y"]

            for i in range(1, len(detected_results)):
                curr = detected_results[i]
                gap_x = curr["x"] - last_x_end
                gap_y = abs(curr["y"] - last_y)

                is_same_row = gap_y < 40
                is_close_x = gap_x < 20

                if is_same_row and is_close_x:
                    current_num += curr["val"]
                else:
                    final_string_parts.append(current_num)
                    current_num = curr["val"]

                last_x_end = curr["x"] + curr["w"]
                last_y = curr["y"]

            final_string_parts.append(current_num)

        result_str = "  ".join(final_string_parts) if final_string_parts else "None"

        self.result_var.set(f"Result: {result_str}")
        self.display_image(processed_img)

        timestamp_name = f"scan_{int(time.time())}.jpg"
        save_path = os.path.join(HISTORY_IMG_DIR, timestamp_name)
        cv2.imwrite(save_path, processed_img)
        self.save_history(timestamp_name, result_str, scan_type_str)


if __name__ == "__main__":
    app = ModernDigitApp()
    app.mainloop()