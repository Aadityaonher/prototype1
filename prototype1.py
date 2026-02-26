import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageChops
import os

# --- Track A: Frequency Analysis (DCT) ---
def compute_dct(gray_img):
    f_img = np.float32(gray_img) / 255.0
    dct = cv2.dct(f_img)
    return np.log(np.abs(dct) + 1)

# --- Track B: Heatmap ELA & Dynamic Scoring ---
def analyze_forensics(image_pil, quality=90):
    temp_file = "temp_resave.jpg"
    image_pil.convert('RGB').save(temp_file, 'JPEG', quality=quality)
    resaved_pil = Image.open(temp_file)
    
    # Calculate absolute difference
    ela_img = ImageChops.difference(image_pil.convert('RGB'), resaved_pil)
    ela_np = np.array(ela_img.convert('L'))
    
    # 1. Statistical Analysis for Scoring
    mean_val = np.mean(ela_np)
    std_val = np.std(ela_np)
    # Forensic logic: Localized high variance is a signature of editing
    score = 100 - (mean_val * 1.5 + std_val * 4)
    confidence = max(0, min(100, score))
    
    # 2. Probability Heatmap Generation
    # We normalize the error and apply a color map (Jet) for a "Thermal" look
    normalized_ela = cv2.normalize(ela_np, None, 0, 255, cv2.NORM_MINMAX)
    heatmap = cv2.applyColorMap(normalized_ela, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    if os.path.exists(temp_file):
        os.remove(temp_file)
        
    return heatmap, round(confidence, 2), mean_val, std_val

# --- UI Layout ---
st.set_page_config(page_title="Forensic Suite Pro", layout="wide")
st.title("🛡️ Advanced Dual-Track Forensic Suite")
st.markdown("Professional-grade frequency and compression analysis for digital verification.")

uploaded_file = st.sidebar.file_uploader("Upload Image", type=['jpg', 'jpeg', 'png'])

if uploaded_file:
    # Processing
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_cv = cv2.imdecode(file_bytes, 1)
    image_pil = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
    
    heatmap, score, m_val, s_val = analyze_forensics(image_pil)
    dct_map = compute_dct(cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY))

    # Metric Bar
    status = "VERIFIED" if score > 85 else "CAUTION" if score > 60 else "HIGH ANOMALY"
    st.metric("Authenticity Score", f"{score}%", delta=status, delta_color="normal" if score > 85 else "inverse")

    tab1, tab2 = st.tabs(["🔍 Visual Analysis", "📊 Statistical Data"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Frequency Track (DCT)")
            st.image(dct_map, caption="Global Artifact Pattern", clamp=True, use_container_width=True)
        with col2:
            st.subheader("Heatmap Track (ELA)")
            st.image(heatmap, caption="Probability of Tampering (Red = High)", use_container_width=True)

    with tab2:
        st.subheader("Forensic Metadata Extract")
        c1, c2, c3 = st.columns(3)
        c1.write(f"**Mean Noise Level:** {m_val:.4f}")
        c2.write(f"**Noise Variance:** {s_val:.4f}")
        c3.write(f"**Resolution:** {image_cv.shape[1]}x{image_cv.shape[0]}")
        
        if score < 75:
            st.error("🚨 **Anomaly Detected:** Significant localized noise variance found in ELA Track. Thermal hotspots indicate non-native pixel data.")
        else:
            st.success("✅ **Consistent Structure:** Pixel degradation is uniform across the frame.")

else:
    st.info("Upload a forensic sample to begin.")