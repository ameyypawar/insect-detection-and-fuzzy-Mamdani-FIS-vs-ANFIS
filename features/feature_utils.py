"""Low-level feature extraction functions for images."""
import cv2
import numpy as np
from scipy.stats import skew
from skimage.feature import local_binary_pattern


def extract_color_histogram(img, bins=16):
    """RGB + HSV histograms. Returns 96-dim vector."""
    features = []
    # RGB histograms
    for i in range(3):
        hist = cv2.calcHist([img], [i], None, [bins], [0, 256])
        hist = hist.flatten() / (hist.sum() + 1e-8)
        features.append(hist)
    # HSV histograms
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    for i in range(3):
        upper = 180 if i == 0 else 256
        hist = cv2.calcHist([hsv], [i], None, [bins], [0, upper])
        hist = hist.flatten() / (hist.sum() + 1e-8)
        features.append(hist)
    return np.concatenate(features)


def extract_color_statistics(img):
    """Mean, std, skewness for RGB + HSV channels. Returns 18-dim vector."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    features = []
    for channel_img in [img, hsv]:
        for i in range(3):
            ch = channel_img[:, :, i].astype(np.float64).flatten()
            features.extend([ch.mean(), ch.std(), skew(ch)])
    return np.array(features)


def extract_lbp(img, P=24, R=3):
    """Local Binary Pattern histogram. Returns 26-dim vector."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P, R, method="uniform")
    n_bins = P + 2  # P uniform patterns + 1 non-uniform
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype(np.float64) / (hist.sum() + 1e-8)
    return hist


def extract_glcm(img, distances=(1, 3)):
    """Gray-Level Co-occurrence Matrix features. Returns 10-dim vector."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Quantize to 64 levels
    gray = (gray / 4).astype(np.uint8)
    n_levels = 64
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    dx_dy = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]

    all_features = []
    for d in distances:
        props = {name: [] for name in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]}
        for (dy, dx) in dx_dy:
            dy_s, dx_s = dy * d, dx * d
            # Build GLCM manually
            rows, cols = gray.shape
            y1_s = max(0, -dy_s)
            y1_e = rows - max(0, dy_s)
            x1_s = max(0, -dx_s)
            x1_e = cols - max(0, dx_s)
            region1 = gray[y1_s:y1_e, x1_s:x1_e]
            region2 = gray[y1_s + dy_s:y1_e + dy_s, x1_s + dx_s:x1_e + dx_s]
            glcm = np.zeros((n_levels, n_levels), dtype=np.float64)
            for i, j in zip(region1.flatten(), region2.flatten()):
                glcm[i, j] += 1
            glcm = glcm / (glcm.sum() + 1e-8)
            # Properties
            ii, jj = np.meshgrid(range(n_levels), range(n_levels), indexing='ij')
            ii = ii.astype(np.float64)
            jj = jj.astype(np.float64)
            props["contrast"].append(np.sum(glcm * (ii - jj) ** 2))
            props["dissimilarity"].append(np.sum(glcm * np.abs(ii - jj)))
            props["homogeneity"].append(np.sum(glcm / (1.0 + (ii - jj) ** 2)))
            props["energy"].append(np.sqrt(np.sum(glcm ** 2)))
            mu_i = np.sum(ii * glcm)
            mu_j = np.sum(jj * glcm)
            sig_i = np.sqrt(np.sum(glcm * (ii - mu_i) ** 2))
            sig_j = np.sqrt(np.sum(glcm * (jj - mu_j) ** 2))
            if sig_i > 1e-8 and sig_j > 1e-8:
                corr = np.sum(glcm * (ii - mu_i) * (jj - mu_j)) / (sig_i * sig_j)
            else:
                corr = 0.0
            props["correlation"].append(corr)
        # Average over angles for this distance
        for name in props:
            all_features.append(np.mean(props[name]))
    return np.array(all_features)


def extract_hu_moments(img):
    """Log-transformed Hu moments. Returns 7-dim vector."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    moments = cv2.moments(gray)
    hu = cv2.HuMoments(moments).flatten()
    # Log transform for scale invariance
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    return hu


def extract_edge_features(img):
    """Edge density and mean gradient. Returns 2-dim vector."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    mean_gradient = magnitude.mean() / 255.0
    return np.array([edge_density, mean_gradient])


def extract_all_features(img):
    """Extract all features from a single image. Returns 159-dim vector."""
    features = np.concatenate([
        extract_color_histogram(img),       # 96
        extract_color_statistics(img),      # 18
        extract_lbp(img),                   # 26
        extract_glcm(img),                  # 10
        extract_hu_moments(img),            # 7
        extract_edge_features(img),         # 2
    ])
    return features
