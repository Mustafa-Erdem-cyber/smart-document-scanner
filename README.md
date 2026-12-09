# Smart Document Scanner and Image Enhancement Using OpenCV

**Istanbul Okan University | Computer Engineering | Image Processing**

**Student:** Mustafa Erdem  
**Student ID:** 210212054  
**Instructor:** Dr. Sina Alp

## About the Project

This project implements a document scanner using **classical image processing** techniques. It locates a paper document in a photograph, estimates four corners, corrects perspective distortion, and produces a readable enhanced image. A Streamlit interface provides interactive upload, before/after previews, and PNG export. No model training or external dataset is required.

## Live Application

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smart-document-scanner-erdem.streamlit.app/)

The application is available online and can be tested without installing any software locally.


## Project Report and Presentation

- [Complete project report (PDF)](docs/Smart_Document_Scanner_Report.pdf)
- [Five-slide presentation (PowerPoint)](docs/Smart_Document_Scanner_Presentation.pptx)

Local review on 9 December 2026: 10 processing tests passed; all four modes processed the included sample and encoded PNG. Browser UI and public deployment still require verification.

## Project Poster

[View the academic project poster (PDF)](Smart_Document_Scanner_Project_Poster.pdf)

## How It Works

1. **Input:** User uploads a JPEG or PNG photograph.
2. **Preprocessing:** Convert to grayscale and apply Gaussian smoothing.
3. **Edge detection:** Apply Canny edge detection and morphological closing.
4. **Contour analysis:** Find a large convex quadrilateral representing the page.
5. **Perspective correction:** Sort the corners and apply a projective transform.
6. **Enhancement:** Choose adaptive thresholding, CLAHE-enhanced color, grayscale, or original color.
7. **Export:** Download the processed result as a PNG file.

If no reliable four-corner contour is found, the app **warns the user and skips perspective correction**, but still allows image enhancement.

## Technologies

- Python 3.10+
- OpenCV: edge detection, contours, perspective warping, adaptive thresholding, CLAHE
- NumPy: numerical arrays and geometric operations
- Streamlit: web user interface
- pytest: automated tests

## Repository Structure

```text
smart-document-scanner/
├── README.md
├── Smart_Document_Scanner_Project_Poster.pdf
├── docs/
│   ├── Smart_Document_Scanner_Report.pdf
│   └── Smart_Document_Scanner_Presentation.pptx
├── app.py
├── image_processing.py
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
├── .streamlit/config.toml
├── sample_images/sample_document.jpg
├── results/sample_scanned.png
├── results/pipeline_comparison.png
└── tests/test_image_processing.py
```

## Installation

```bash
git clone <your-repository-url>
cd smart-document-scanner
python -m venv .venv
```

Activate the environment:

**Windows PowerShell:**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

Open the local address printed by Streamlit (typically `http://localhost:8501`). Upload `sample_images/sample_document.jpg`, choose an enhancement mode, and download the processed PNG.

## Sample Results

### Pipeline comparison

![Pipeline comparison](results/pipeline_comparison.png)

### Enhanced scanned output

![Enhanced document](results/sample_scanned.png)

The included example is a **synthetically generated demonstration**, not a real benchmark dataset. Output depends on image lighting, background, and document geometry.

## Run Automated Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover corner ordering, perspective output dimensions, detection on a synthetic example, enhancement modes, fallback behavior, and invalid inputs.

## Expected Results and Limitations

- Detect and straighten high-contrast, clearly visible rectangular pages.
- Improve readability with adaptive black-and-white thresholding.
- Support optional color-preserving enhancement.
- Limitations: severe shadows, curled pages, occlusions, cluttered backgrounds, and weak boundaries may cause detection to fail. The app explicitly reports this and does not claim successful rectification.
- This project does **not** perform OCR or handwriting recognition.

## Project Status

**Implemented:** image processing pipeline, Streamlit UI, synthetic sample, output images, tests, and project poster. Performance on diverse real-world documents has not been quantitatively benchmarked.

## References

1. OpenCV documentation: [Contours](https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html)
2. OpenCV documentation: [Geometric transformations](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html)
3. OpenCV documentation: [Image thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html)
4. Streamlit documentation: [st.file_uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)

## Academic Integrity

Implementation and synthetic demonstration images are included for educational use. The project is designed to be understood, explained, tested, and extended by the student.
