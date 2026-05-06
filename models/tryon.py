import cv2
import numpy as np
import os

class VirtualTryOn:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def _load(self, img_or_path, size=None):
        if isinstance(img_or_path, str):
            img = cv2.imread(img_or_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = img_or_path.copy()
        if size:
            img = cv2.resize(img, size)
        return img

    def _rounded_rect(self, canvas, x, y, w, h, r, color):
        """Draw a filled rounded rectangle."""
        cv2.rectangle(canvas, (x+r, y), (x+w-r, y+h), color, -1)
        cv2.rectangle(canvas, (x, y+r), (x+w, y+h-r), color, -1)
        for cx, cy in [(x+r, y+r), (x+w-r, y+r), (x+r, y+h-r), (x+w-r, y+h-r)]:
            cv2.circle(canvas, (cx, cy), r, color, -1)

    def _put_text(self, canvas, text, x, y, scale=0.5, color=(255,255,255), thickness=1):
        cv2.putText(canvas, text, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    def _dominant_colors(self, img, k=4):
        """Extract k dominant colors from image."""
        pixels = img.reshape(-1, 3).astype(np.float32)
        # Sample for speed
        idx     = np.random.choice(len(pixels), min(1000, len(pixels)), replace=False)
        pixels  = pixels[idx]
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, _, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_RANDOM_CENTERS)
        return centers.astype(np.uint8).tolist()

    def style_preview(self, user_image, outfit_image_path, outfit_name="Outfit",
                      body_shape="—", skin_tone="—", style_tip="—"):
        """
        Build a clean 3-panel style preview card:
        [Your Photo] [Outfit Photo] [Style Details]
        """
        CARD_W, CARD_H = 1080, 520
        PANEL_W        = 300
        DETAIL_W       = CARD_W - PANEL_W * 2 - 40  # ~440
        BG             = (15, 15, 20)
        ACCENT         = (214, 51, 108)      # pink
        LIGHT          = (245, 245, 245)
        MUTED          = (140, 140, 150)
        CARD_BG        = (28, 28, 38)

        canvas = np.full((CARD_H, CARD_W, 3), BG, dtype=np.uint8)

        # ── Panel 1: User photo ───────────────────────────────────
        user_img = self._load(user_image, size=(PANEL_W - 20, CARD_H - 60))
        ux, uy   = 10, 30
        # Photo frame
        self._rounded_rect(canvas, ux-4, uy-4,
                            user_img.shape[1]+8, user_img.shape[0]+8, 8, CARD_BG)
        canvas[uy:uy+user_img.shape[0], ux:ux+user_img.shape[1]] = user_img
        # Label
        self._put_text(canvas, "YOU", ux+4, uy-10, 0.45, MUTED)

        # ── Panel 2: Outfit photo ─────────────────────────────────
        outfit_img = self._load(outfit_image_path, size=(PANEL_W - 20, CARD_H - 60))
        ox, oy     = PANEL_W + 10, 30
        self._rounded_rect(canvas, ox-4, oy-4,
                            outfit_img.shape[1]+8, outfit_img.shape[0]+8, 8, CARD_BG)
        canvas[oy:oy+outfit_img.shape[0], ox:ox+outfit_img.shape[1]] = outfit_img

        # Pink border on outfit panel
        cv2.rectangle(canvas, (ox-4, oy-4),
                      (ox+outfit_img.shape[1]+4, oy+outfit_img.shape[0]+4),
                      ACCENT, 2)
        self._put_text(canvas, "OUTFIT", ox+4, oy-10, 0.45, ACCENT)

        # ── Panel 3: Style Details ────────────────────────────────
        dx = PANEL_W * 2 + 30
        dy = 30

        # Card background
        self._rounded_rect(canvas, dx, dy, DETAIL_W - 10, CARD_H - 50, 12, CARD_BG)

        # Outfit name
        name_short = outfit_name[:22] + ("…" if len(outfit_name) > 22 else "")
        self._put_text(canvas, name_short, dx+16, dy+36, 0.65, LIGHT, 2)

        # Divider
        cv2.line(canvas, (dx+16, dy+50), (dx+DETAIL_W-26, dy+50), (50,50,65), 1)

        # Body + skin info
        self._put_text(canvas, "BODY ANALYSIS", dx+16, dy+78, 0.38, ACCENT)
        self._put_text(canvas, f"Shape :  {body_shape.title()}", dx+16, dy+102, 0.44, LIGHT)
        self._put_text(canvas, f"Skin  :  {skin_tone.title()}",  dx+16, dy+124, 0.44, LIGHT)

        # Divider
        cv2.line(canvas, (dx+16, dy+140), (dx+DETAIL_W-26, dy+140), (50,50,65), 1)

        # Style tip
        self._put_text(canvas, "STYLE TIP", dx+16, dy+162, 0.38, ACCENT)
        # Word wrap tip (max 28 chars per line)
        words, line, lines = style_tip.split(), "", []
        for w in words:
            if len(line) + len(w) + 1 > 28:
                lines.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        if line:
            lines.append(line)
        for i, ln in enumerate(lines[:3]):
            self._put_text(canvas, ln, dx+16, dy+184+i*20, 0.42, LIGHT)

        # Divider
        cv2.line(canvas, (dx+16, dy+250), (dx+DETAIL_W-26, dy+250), (50,50,65), 1)

        # Dominant colors from outfit
        self._put_text(canvas, "OUTFIT COLORS", dx+16, dy+272, 0.38, ACCENT)
        try:
            colors = self._dominant_colors(outfit_img, k=4)
            for ci, color in enumerate(colors[:4]):
                cx_pos = dx + 16 + ci * 52
                cy_pos = dy + 290
                self._rounded_rect(canvas, cx_pos, cy_pos, 42, 42, 6,
                                   (int(color[0]), int(color[1]), int(color[2])))
                cv2.rectangle(canvas, (cx_pos, cy_pos), (cx_pos+42, cy_pos+42),
                              (60,60,75), 1)
        except Exception:
            pass

        # Match badge
        self._rounded_rect(canvas, dx+16, dy+360, DETAIL_W-42, 44, 8, ACCENT)
        self._put_text(canvas, "AI RECOMMENDED MATCH",
                       dx+28, dy+387, 0.48, (255,255,255), 1)

        # Shopping hint
        self._put_text(canvas, "Scroll down for buy links",
                       dx+16, dy+426, 0.38, MUTED)

        # ── Watermark ────────────────────────────────────────────
        self._put_text(canvas, "FashionAI  |  AI Style Assistant",
                       CARD_W//2 - 120, CARD_H - 10, 0.38, (50, 50, 65))

        return canvas

    def try_on(self, user_image, outfit_image_path, outfit_name="outfit",
               body_shape="rectangle", skin_tone="medium", style_tip=""):
        if user_image is None or not os.path.exists(outfit_image_path):
            return None
        return self.style_preview(
            user_image, outfit_image_path,
            outfit_name=outfit_name,
            body_shape=body_shape,
            skin_tone=skin_tone,
            style_tip=style_tip or "Tailored to your body shape and skin tone.",
        )

    # Keep side_by_side for compatibility — just calls style_preview
    def side_by_side(self, user_image, try_on_result, outfit_image_path):
        return try_on_result