"""Run with: streamlit run app.py"""
import cv2
import numpy as np
import streamlit as st
from image_processing import scan_document

st.set_page_config(page_title='Smart Document Scanner', page_icon='📄', layout='wide')
st.title('Smart Document Scanner')
st.caption('Image Processing Course Project | Mustafa Erdem | 210212054')
st.write('Upload a photograph of a document to detect its outline, correct perspective, and improve readability.')
mode = st.selectbox('Output mode', ['Adaptive B&W', 'Enhanced color', 'Grayscale', 'Original color'])
file = st.file_uploader('Upload JPG, JPEG, or PNG', type=['jpg', 'jpeg', 'png'])
if file is not None:
    if file.size > 15 * 1024 * 1024:
        st.error('File too large. Please upload an image under 15 MB.')
        st.stop()
    array = np.frombuffer(file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        st.error('Could not decode this image. Please try another JPG or PNG.')
        st.stop()
    try:
        result = scan_document(image, mode)
    except (ValueError, cv2.error) as exc:
        st.error(f'Image processing failed: {exc}')
        st.stop()
    if not result.detected:
        st.warning('No reliable four-corner document boundary found. Showing enhancement without perspective correction.')
    left, right = st.columns(2)
    with left:
        st.subheader('Original / detected boundary')
        st.image(cv2.cvtColor(result.preview, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.subheader('Edge detection')
        st.image(result.edges, clamp=True, use_container_width=True)
    with right:
        st.subheader('Perspective correction')
        st.image(cv2.cvtColor(result.corrected, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.subheader('Enhanced scan')
        output = result.enhanced
        st.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB) if output.ndim == 3 else output, use_container_width=True)
    ok, encoded = cv2.imencode('.png', output)
    if ok:
        st.download_button('Download processed PNG', data=encoded.tobytes(), file_name='scanned_document.png', mime='image/png')
else:
    st.info('Try the included sample_images/sample_document.jpg to get started.')
