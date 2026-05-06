# ✦ Atieler AI

AI-Powered Fashion Recommendation & Virtual Try-On System built using CLIP, FAISS, NLP, OpenCV, and Gradio.

---

## ✨ Features

### 👗 Personalized Outfit Recommendations
- Upload your photo
- Describe your desired fashion style
- Get AI-based personalized outfit suggestions

### 🔬 Body Analysis
Automatically detects:
- Body Shape
- Skin Tone
- Height Category
- Suitable Fashion Styles
- Matching Color Palette

### 🧠 NLP-Based Style Understanding
Understands:
- Occasion
- Style Preference
- Season

### 🎯 Smart Recommendation Engine
Uses:
- CLIP Embeddings
- FAISS Similarity Search
- Intelligent Re-ranking

### ✨ Virtual Try-On
- Upload your image
- Select outfit from catalog
- Preview AI-generated try-on results

### 🛍️ Shopping Links
Direct search links for:
- Myntra
- Ajio
- Amazon
- Flipkart
- Meesho
- Nykaa Fashion

---

# 🧠 Tech Stack

| Technology | Usage |
|---|---|
| Python | Backend |
| Gradio | UI |
| CLIP | Text-Image Embeddings |
| FAISS | Similarity Search |
| OpenCV | Image Processing |
| NumPy | Data Processing |
| PIL | Image Handling |

---

# 📂 Project Structure

```bash
Atieler-AI/
│
├── app.py
├── requirements.txt
│
├── models/
│   ├── clip_encoder.py
│   ├── nlp_parser.py
│   ├── body_analysis.py
│   └── tryon.py
│
├── data/
│   ├── catalog/
│   └── embeddings/
│       ├── index.faiss
│       └── metadata.json
│
└── README.md
```

---

# ⚙️ Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/Sakshiiikashyap/Atieler-AI.git
cd Atieler-AI
```

---

## 2️⃣ Create Virtual Environment

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### Mac/Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Application

```bash
python app.py
```

Application will run on:

```bash
http://127.0.0.1:7860
```

---

# 🖼️ How It Works

## Recommendation Pipeline

```text
User Image
   ↓
Body Analysis
   ↓
NLP Style Parsing
   ↓
CLIP Embedding
   ↓
FAISS Search
   ↓
Outfit Re-ranking
   ↓
Top Recommendations
```

---

## Virtual Try-On Pipeline

```text
User Photo
   +
Selected Outfit
   ↓
Virtual Try-On Engine
   ↓
Generated Preview
```

---

# 🚀 Future Improvements

- Real-time AI outfit generation
- AI Fashion Chatbot
- Fashion Trend Prediction
- Mobile App Support
- Multi-language Support
- Personalized Wardrobe System

---

# 👩‍💻 Authors

### Sakshi  
Web Developer • ML Student • AI Enthusiast

### Anuridhi  
Web Developer • ML Student • AI Enthusiast

---

# 📜 License

This project is licensed under the MIT License.

---

# ⭐ Acknowledgements

- OpenAI CLIP
- FAISS
- Gradio
- OpenCV

---

# 💡 Example Prompts

```text
ethnic outfit for a wedding, not too heavy
```

```text
formal office wear professional
```

```text
light summer beach vacation dress
```

```text
casual everyday college outfit
```
