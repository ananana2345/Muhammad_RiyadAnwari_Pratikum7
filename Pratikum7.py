import cv2
import numpy as np
import matplotlib.pyplot as plt
import pywt
import time
from skimage.metrics import peak_signal_noise_ratio as psnr

# =========================================================
# 1. LOAD IMAGE
# =========================================================
img_natural = cv2.imread('image3.jpeg')
img_noise = cv2.imread('image4.jpeg')

if img_natural is None or img_noise is None:
    raise FileNotFoundError("Pastikan image3.jpeg dan image4.jpeg ada!")

img_natural = cv2.cvtColor(img_natural, cv2.COLOR_BGR2RGB)
img_noise = cv2.cvtColor(img_noise, cv2.COLOR_BGR2RGB)

shape_nat = img_natural.shape[:2]
shape_noise = img_noise.shape[:2]

# =========================================================
# 2. FFT RGB
# =========================================================
def fft_rgb(img):
    fshift_channels, mag, phase = [], [], []
    for i in range(3):
        f = np.fft.fft2(img[:,:,i])
        fshift = np.fft.fftshift(f)
        fshift_channels.append(fshift)
        mag.append(np.abs(fshift))
        phase.append(np.angle(fshift))
    return fshift_channels, mag, phase

# =========================================================
# 3. RECONSTRUCTION
# =========================================================
def recon_phase_only(phase_channels):
    result = []
    for ph in phase_channels:
        comp = np.exp(1j*ph)
        img_back = np.fft.ifft2(np.fft.ifftshift(comp))
        result.append(np.abs(img_back))
    return np.clip(np.stack(result, axis=2),0,255)

def recon_mag_only(mag_channels):
    result = []
    for mag in mag_channels:
        comp = mag
        img_back = np.fft.ifft2(np.fft.ifftshift(comp))
        result.append(np.abs(img_back))
    return np.clip(np.stack(result, axis=2),0,255)

# =========================================================
# 4. FILTERS
# =========================================================
def ideal_lowpass(shape, cutoff):
    rows, cols = shape
    crow, ccol = rows//2 , cols//2
    Y, X = np.ogrid[:rows, :cols]
    mask = ((Y-crow)**2 + (X-ccol)**2) <= cutoff**2
    return mask.astype(float)

def gaussian_lowpass(shape, cutoff):
    rows, cols = shape
    crow, ccol = rows//2 , cols//2
    Y, X = np.ogrid[:rows, :cols]
    d2 = (Y-crow)**2 + (X-ccol)**2
    return np.exp(-d2/(2*(cutoff**2)))

def bandpass_filter(shape, low, high):
    return ideal_lowpass(shape, high) - ideal_lowpass(shape, low)

def notch_filter(shape, points, radius=20):
    rows, cols = shape
    mask = np.ones((rows, cols))
    for (x,y) in points:
        cv2.circle(mask, (y,x), radius, 0, -1)
    return mask

def apply_filter_rgb(fshift_channels, mask):
    result = []
    for fshift in fshift_channels:
        filtered = fshift * mask
        img_back = np.fft.ifft2(np.fft.ifftshift(filtered))
        result.append(np.abs(img_back))
    return np.clip(np.stack(result, axis=2),0,255)

# =========================================================
# ================= FFT PROCESS ===========================
# =========================================================
start_fft = time.time()
fshift_nat, mag_nat, phase_nat = fft_rgb(img_natural)
fft_time = time.time() - start_fft

dominant_freq = np.unravel_index(np.argmax(mag_nat[0]), shape_nat)
print("Dominant Frequency (Natural Image):", dominant_freq)

phase_only = recon_phase_only(phase_nat)
mag_only = recon_mag_only(mag_nat)

# =========================================================
# ================= FILTERING =============================
# =========================================================
start_filter = time.time()

ideal_lp = apply_filter_rgb(fshift_nat, ideal_lowpass(shape_nat,60))
ideal_hp = apply_filter_rgb(fshift_nat, 1-ideal_lowpass(shape_nat,60))
gauss_lp = apply_filter_rgb(fshift_nat, gaussian_lowpass(shape_nat,50))
gauss_hp = apply_filter_rgb(fshift_nat, 1-gaussian_lowpass(shape_nat,50))
bandpass = apply_filter_rgb(fshift_nat, bandpass_filter(shape_nat,20,80))

filter_time = time.time() - start_filter
# Notch untuk noise
fshift_noise, _, _ = fft_rgb(img_noise)
mask_notch = notch_filter(shape_noise, [(100,100),(200,200)], 20)
notch_result = apply_filter_rgb(fshift_noise, mask_notch)

# =========================================================
# ================= WAVELET ===============================
# =========================================================
def wavelet_process(img, wavelet):
    coeffs_all = []
    for i in range(3):
        coeffs = pywt.wavedec2(img[:,:,i], wavelet, level=2)
        coeffs_all.append(coeffs)
    return coeffs_all

def wavelet_recon(coeffs_all, wavelet):
    result = []
    for coeffs in coeffs_all:
        recon = pywt.waverec2(coeffs, wavelet)
        result.append(recon)
    return np.clip(np.stack(result, axis=2),0,255)

start_wavelet = time.time()
coeffs_haar = wavelet_process(img_natural,'haar')
recon_haar = wavelet_recon(coeffs_haar,'haar')
coeffs_db4 = wavelet_process(img_natural,'db4')
recon_db4 = wavelet_recon(coeffs_db4,'db4')
wavelet_time = time.time() - start_wavelet

# Rekonstruksi LL only
coeffs_LL_only = []
for coeff in coeffs_haar:
    LL, (LH2,HL2,HH2), (LH1,HL1,HH1) = coeff
    zero2 = (np.zeros_like(LH2),np.zeros_like(HL2),np.zeros_like(HH2))
    zero1 = (np.zeros_like(LH1),np.zeros_like(HL1),np.zeros_like(HH1))
    coeffs_LL_only.append((LL,zero2,zero1))

recon_LL_only = wavelet_recon(coeffs_LL_only,'haar')

# =========================================================
# ================= FUNGSI TAMPIL =========================
# =========================================================
def show_image(title, img, cmap=None):
    plt.figure(figsize=(6,5))
    if cmap:
        plt.imshow(img, cmap=cmap)
    else:
        plt.imshow(img)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

# =========================================================
# ============ TAMPILKAN SATU PER SATU ====================
# =========================================================
show_image("Original Image", img_natural)
show_image("Magnitude Spectrum", np.log(1+mag_nat[0]), cmap='gray')
show_image("Phase Spectrum", phase_nat[0], cmap='gray')
show_image("Phase Only Reconstruction", phase_only.astype(np.uint8))
show_image("Magnitude Only Reconstruction", mag_only.astype(np.uint8))
show_image("Ideal Lowpass", ideal_lp.astype(np.uint8))
show_image("Ideal Highpass", ideal_hp.astype(np.uint8))
show_image("Gaussian Lowpass", gauss_lp.astype(np.uint8))
show_image("Gaussian Highpass", gauss_hp.astype(np.uint8))
show_image("Bandpass Filter", bandpass.astype(np.uint8))
show_image("Notch Filter Result", notch_result.astype(np.uint8))

LL, (LH2,HL2,HH2), _ = coeffs_haar[0]
show_image("Wavelet LL (Level 2)", LL, cmap='gray')
show_image("Wavelet LH (Level 2)", LH2, cmap='gray')
show_image("Wavelet HL (Level 2)", HL2, cmap='gray')
show_image("Wavelet HH (Level 2)", HH2, cmap='gray')

show_image("Reconstruction Haar", recon_haar.astype(np.uint8))
show_image("Reconstruction db4", recon_db4.astype(np.uint8))
show_image("Reconstruction LL Only", recon_LL_only.astype(np.uint8))

# =========================================================
# ==================== TABEL TERAKHIR =====================
# =========================================================
columns = ["Metode", "PSNR (dB)", "Waktu (s)"]

data = [
    ["Phase Only", f"{psnr(img_natural, phase_only.astype(np.uint8)):.2f}", f"{fft_time:.4f}"],
    ["Magnitude Only", f"{psnr(img_natural, mag_only.astype(np.uint8)):.2f}", f"{fft_time:.4f}"],
    ["Ideal Lowpass", f"{psnr(img_natural, ideal_lp.astype(np.uint8)):.2f}", f"{filter_time:.4f}"],
    ["Gaussian Lowpass", f"{psnr(img_natural, gauss_lp.astype(np.uint8)):.2f}", f"{filter_time:.4f}"],
    ["Wavelet Haar", f"{psnr(img_natural, recon_haar.astype(np.uint8)):.2f}", f"{wavelet_time:.4f}"],
    ["Wavelet db4", f"{psnr(img_natural, recon_db4.astype(np.uint8)):.2f}", f"{wavelet_time:.4f}"],
    ["Wavelet LL Only", f"{psnr(img_natural, recon_LL_only.astype(np.uint8)):.2f}", f"{wavelet_time:.4f}"],
]

fig, ax = plt.subplots(figsize=(10,5))
ax.axis('off')

table = ax.table(cellText=data, colLabels=columns, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.5)

plt.title("Perbandingan PSNR dan Waktu Komputasi", fontsize=14, pad=20)
plt.show()