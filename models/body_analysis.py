import cv2
import numpy as np
import os

class BodyAnalyzer:
    def __init__(self):
        print("Loading body analyzer (YOLOv8 Pose)...")
        try:
            from ultralytics import YOLO
            # Downloads yolov8n-pose.pt automatically on first run (~6MB)
            self.model      = YOLO("yolov8n-pose.pt")
            self.use_yolo   = True
            print("YOLOv8 pose model loaded.")
        except Exception as e:
            print(f"YOLOv8 not available ({e}) — using OpenCV fallback.")
            self.use_yolo   = False

        # OpenCV face detector always available as fallback
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        print("Body analyzer ready.")

    # ── YOLOv8 keypoint indices ───────────────────────────────────────────────
    # 0:nose 1:left_eye 2:right_eye 3:left_ear 4:right_ear
    # 5:left_shoulder 6:right_shoulder 7:left_elbow 8:right_elbow
    # 9:left_wrist 10:right_wrist 11:left_hip 12:right_hip
    # 13:left_knee 14:right_knee 15:left_ankle 16:right_ankle

    def _dist(self, p1, p2):
        """Euclidean distance between two keypoints."""
        return float(np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2))

    def _midpoint(self, p1, p2):
        return ((p1[0]+p2[0])/2, (p1[1]+p2[1])/2)

    # ── 1. Pose analysis with YOLOv8 ─────────────────────────────────────────
    def _analyze_with_yolo(self, image_path: str) -> dict:
        results = self.model(image_path, verbose=False)

        if not results or len(results[0].keypoints.xy) == 0:
            return None  # No person detected

        # Get keypoints of first detected person
        kp    = results[0].keypoints.xy[0].cpu().numpy()  # shape (17, 2)
        conf  = results[0].keypoints.conf[0].cpu().numpy() if \
                results[0].keypoints.conf is not None else np.ones(17)

        def get(idx):
            """Returns keypoint if confidence > 0.3, else None."""
            if conf[idx] > 0.3 and (kp[idx][0] > 0 or kp[idx][1] > 0):
                return (float(kp[idx][0]), float(kp[idx][1]))
            return None

        l_shoulder = get(5)
        r_shoulder = get(6)
        l_hip      = get(11)
        r_hip      = get(12)
        l_ankle    = get(15)
        r_ankle    = get(16)
        nose       = get(0)

        # Need at least shoulders and hips
        if not all([l_shoulder, r_shoulder, l_hip, r_hip]):
            return None

        shoulder_w = self._dist(l_shoulder, r_shoulder)
        hip_w      = self._dist(l_hip, r_hip)

        # Waist estimation — midpoint between shoulders and hips
        mid_shoulder = self._midpoint(l_shoulder, r_shoulder)
        mid_hip      = self._midpoint(l_hip, r_hip)
        waist_y      = mid_shoulder[1] + (mid_hip[1] - mid_shoulder[1]) * 0.5
        # Estimate waist width as 85% of min(shoulder, hip)
        waist_w      = min(shoulder_w, hip_w) * 0.85

        sh_ratio = shoulder_w / hip_w if hip_w > 0 else 1.0
        wh_ratio = waist_w    / hip_w if hip_w > 0 else 0.85

        # ── Body shape classification ─────────────────────────────
        if sh_ratio >= 0.92 and sh_ratio <= 1.10 and wh_ratio < 0.80:
            body_shape = "hourglass"
        elif sh_ratio < 0.88:
            body_shape = "pear"
        elif sh_ratio > 1.18:
            body_shape = "inverted-triangle"
        elif wh_ratio > 0.92:
            body_shape = "apple"
        else:
            body_shape = "rectangle"

        # ── Height estimation ─────────────────────────────────────
        img = cv2.imread(image_path)
        h   = img.shape[0] if img is not None else 600

        if nose and l_ankle and r_ankle:
            ankle_mid_y = (l_ankle[1] + r_ankle[1]) / 2
            body_px     = ankle_mid_y - nose[1]
            ratio       = body_px / h
            if ratio > 0.72:   height_cat = "tall"
            elif ratio > 0.52: height_cat = "average"
            else:              height_cat = "petite"
        else:
            height_cat = "average"

        return {
            "body_shape":         body_shape,
            "height_category":    height_cat,
            "shoulder_width":     round(shoulder_w, 1),
            "waist_width":        round(waist_w, 1),
            "hip_width":          round(hip_w, 1),
            "shoulder_hip_ratio": round(sh_ratio, 3),
            "waist_hip_ratio":    round(wh_ratio, 3),
            "method":             "yolov8",
        }

    # ── 2. OpenCV fallback ────────────────────────────────────────────────────
    def _analyze_with_opencv(self, image_path: str) -> dict:
        img = cv2.imread(image_path)
        if img is None:
            return {"body_shape": "rectangle", "height_category": "average",
                    "shoulder_width": 0.45, "hip_width": 0.40,
                    "shoulder_hip_ratio": 1.1, "waist_hip_ratio": 0.85,
                    "method": "fallback"}

        h, w  = img.shape[:2]

        def content_width(region):
            if region.size == 0:
                return w * 0.5
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
            col_sums  = np.sum(binary, axis=0)
            nonzero   = np.where(col_sums > binary.shape[0] * 0.1)[0]
            return float(nonzero[-1] - nonzero[0]) if len(nonzero) >= 2 else w * 0.5

        shoulder_w = content_width(img[int(h*0.15):int(h*0.35), :])
        waist_w    = content_width(img[int(h*0.40):int(h*0.55), :])
        hip_w      = content_width(img[int(h*0.55):int(h*0.72), :])

        hip_w      = max(hip_w,      w * 0.1)
        shoulder_w = max(shoulder_w, w * 0.1)
        waist_w    = max(waist_w,    w * 0.1)

        sh_ratio = shoulder_w / hip_w
        wh_ratio = waist_w    / hip_w

        if sh_ratio >= 0.92 and sh_ratio <= 1.10 and wh_ratio < 0.80:
            body_shape = "hourglass"
        elif sh_ratio < 0.88:
            body_shape = "pear"
        elif sh_ratio > 1.18:
            body_shape = "inverted-triangle"
        elif wh_ratio > 0.92:
            body_shape = "apple"
        else:
            body_shape = "rectangle"

        aspect = h / w if w > 0 else 1.5
        if aspect > 2.2:   height_cat = "tall"
        elif aspect > 1.5: height_cat = "average"
        else:              height_cat = "petite"

        return {
            "body_shape":         body_shape,
            "height_category":    height_cat,
            "shoulder_width":     round(shoulder_w, 1),
            "waist_width":        round(waist_w, 1),
            "hip_width":          round(hip_w, 1),
            "shoulder_hip_ratio": round(sh_ratio, 3),
            "waist_hip_ratio":    round(wh_ratio, 3),
            "method":             "opencv",
        }

    # ── 3. Main pose analysis entry point ────────────────────────────────────
    def analyze_pose(self, image_path: str) -> dict:
        if self.use_yolo:
            try:
                result = self._analyze_with_yolo(image_path)
                if result:
                    return result
                print("  YOLOv8: no person detected — using OpenCV fallback")
            except Exception as e:
                print(f"  YOLOv8 error: {e} — using OpenCV fallback")

        return self._analyze_with_opencv(image_path)

    # ── 4. Skin tone detection ────────────────────────────────────────────────
    def analyze_skin_tone(self, image_path: str) -> dict:
        img = cv2.imread(image_path)
        if img is None:
            return {"skin_tone": "medium", "detected_color": "#c68642",
                    "rgb": (198,134,66), "luminance": 140.0}

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w    = img.shape[:2]

        # Try YOLOv8 face keypoints first
        face_region = None
        if self.use_yolo:
            try:
                results = self.model(image_path, verbose=False)
                if results and len(results[0].keypoints.xy) > 0:
                    kp   = results[0].keypoints.xy[0].cpu().numpy()
                    conf = results[0].keypoints.conf[0].cpu().numpy() \
                           if results[0].keypoints.conf is not None else np.ones(17)

                    # Use nose + eyes to estimate face region
                    nose = kp[0] if conf[0] > 0.3 else None
                    leye = kp[1] if conf[1] > 0.3 else None
                    reye = kp[2] if conf[2] > 0.3 else None

                    if nose is not None and leye is not None and reye is not None:
                        eye_dist  = self._dist(leye, reye)
                        face_size = int(eye_dist * 1.8)
                        cx        = int(nose[0])
                        cy        = int(nose[1])
                        y1 = max(0, cy - face_size)
                        y2 = min(h, cy + face_size // 2)
                        x1 = max(0, cx - face_size // 2)
                        x2 = min(w, cx + face_size // 2)
                        region     = img_rgb[y1:y2, x1:x2]
                        if region.size > 0:
                            face_region = region
            except Exception:
                pass

        # Fallback to Haar cascade
        if face_region is None:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(25,25)
            )
            if len(faces) > 0:
                fx, fy, fw, fh = faces[0]
                face_region = img_rgb[fy + int(fh*0.35) : fy + int(fh*0.65),
                                      fx + int(fw*0.15) : fx + int(fw*0.85)]

        # Final fallback: top center
        if face_region is None or face_region.size == 0:
            face_region = img_rgb[int(h*0.08):int(h*0.22),
                                  int(w*0.35):int(w*0.65)]

        pixels  = face_region.reshape(-1, 3)
        r       = int(np.median(pixels[:, 0]))
        g       = int(np.median(pixels[:, 1]))
        b       = int(np.median(pixels[:, 2]))
        lum     = 0.299*r + 0.587*g + 0.114*b

        if lum > 210:   tone = "fair"
        elif lum > 180: tone = "wheatish"
        elif lum > 148: tone = "medium"
        elif lum > 112: tone = "dusky"
        else:           tone = "dark"

        return {
            "skin_tone":      tone,
            "detected_color": f"#{r:02x}{g:02x}{b:02x}",
            "rgb":            (r, g, b),
            "luminance":      round(lum, 1),
        }

    # ── 5. Flattering color palette ───────────────────────────────────────────
    def get_color_palette(self, skin_tone: str) -> list:
        palettes = {
            "fair":     ["#8B0000","#1C3A6E","#2E7D32","#4A148C","#E8D5B7"],
            "wheatish": ["#FF6F00","#1A237E","#880E4F","#33691E","#F3E5AB"],
            "medium":   ["#E65100","#0D47A1","#6A1B9A","#BF360C","#F9A825"],
            "dusky":    ["#F57F17","#00838F","#AD1457","#F4511E","#558B2F"],
            "dark":     ["#FFD600","#00BFA5","#FF4081","#FFFFFF","#FF6D00"],
        }
        return palettes.get(skin_tone, palettes["medium"])

    # ── 6. Style tips ─────────────────────────────────────────────────────────
    def get_style_tips(self, body_shape: str) -> dict:
        tips = {
            "hourglass": {
                "suits": ["wrap dresses","fitted kurtas","A-line lehengas",
                          "belted sarees","bodycon dresses"],
                "avoid": ["boxy cuts","shapeless kaftans","baggy palazzos"],
            },
            "pear": {
                "suits": ["A-line skirts","flared lehengas","boat neck tops",
                          "wide leg palazzos","Anarkali suits"],
                "avoid": ["tight pencil skirts","skinny jeans","hip-pocket bottoms"],
            },
            "apple": {
                "suits": ["empire waist kurtas","Anarkali suits",
                          "flowy maxi dresses","V-neck tops","straight cuts"],
                "avoid": ["tight waistbands","crop tops","fitted minis"],
            },
            "rectangle": {
                "suits": ["peplum tops","ruffled kurtas","layered outfits",
                          "belted kurtas","flared skirts"],
                "avoid": ["straight shapeless cuts","oversized everything"],
            },
            "inverted-triangle": {
                "suits": ["wide-leg pants","flared lehengas","A-line skirts",
                          "V-neck kurtas","palazzo suits"],
                "avoid": ["boat necks","padded shoulders",
                          "strapless tops","off-shoulder cuts"],
            },
        }
        return tips.get(body_shape, tips["rectangle"])

    # ── 7. Full analysis — one call ───────────────────────────────────────────
    def full_analysis(self, image_path: str) -> dict:
        pose_data  = self.analyze_pose(image_path)
        skin_data  = self.analyze_skin_tone(image_path)
        body_shape = pose_data.get("body_shape", "rectangle")
        skin_tone  = skin_data.get("skin_tone",  "medium")

        return {
            "body_shape":      body_shape,
            "height_category": pose_data.get("height_category", "average"),
            "skin_tone":       skin_tone,
            "detected_color":  skin_data.get("detected_color", "#c68642"),
            "color_palette":   self.get_color_palette(skin_tone),
            "style_tips":      self.get_style_tips(body_shape),
            "measurements": {
                "shoulder_hip_ratio": pose_data.get("shoulder_hip_ratio"),
                "waist_hip_ratio":    pose_data.get("waist_hip_ratio"),
                "shoulder_width":     pose_data.get("shoulder_width"),
                "waist_width":        pose_data.get("waist_width"),
                "hip_width":          pose_data.get("hip_width"),
            },
            "detection_method": pose_data.get("method", "unknown"),
        }


# ── Test ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    analyzer  = BodyAnalyzer()
    test_imgs = [f for f in os.listdir("data/catalog")
                 if f.endswith(".jpg")][:3]

    for img_file in test_imgs:
        path   = f"data/catalog/{img_file}"
        result = analyzer.full_analysis(path)

        print(f"\n{'='*60}")
        print(f"Image   : {img_file}")
        print(f"Method  : {result['detection_method']}")
        print(f"Shape   : {result['body_shape']}")
        print(f"Ratios  : shoulder/hip={result['measurements']['shoulder_hip_ratio']}  "
              f"waist/hip={result['measurements']['waist_hip_ratio']}")
        print(f"Height  : {result['height_category']}")
        print(f"Skin    : {result['skin_tone']}  ({result['detected_color']})")
        print(f"Palette : {' '.join(result['color_palette'])}")
        print(f"Wear    : {', '.join(result['style_tips']['suits'][:3])}")
        print(f"Avoid   : {', '.join(result['style_tips']['avoid'])}")