# %%
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
Path("figures").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# %% image 1
img_dir =  'images_A/'
img1 = cv2.imread(img_dir + 'showthrough.png')

# %% image 1 greyscale conversion
img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)

# %% image 1 display greyscale image
plt.figure(figsize=(6, 6))
plt.imshow(img1_gray, cmap = 'gray', vmin = 0, vmax = 255)
plt.title('grayscale image')
plt.axis('off')
plt.show()
cv2.imwrite('gray1_img.png', img1_gray)

# %%  image 1 display intensity histogram
hist = np.bincount(img1_gray.ravel(), minlength=256).astype(float)

print(hist.shape)  # how many bins
print(hist.sum(), img1_gray.size)
print(hist[240:250]) # counts for intensities 240..249

# smoothing the histogram (to get rid of noise)
k = 9  # window size (odd number)
smooth = np.convolve(hist, np.ones(k) / k, mode='same')
print(hist[100:110])
print(smooth[100:110].round(1))

# calculate the borders between foreground, show-through, background
def valley(h, lo, hi):
    """Intensity with the lowest count between lo and hi."""
    return lo + int(np.argmin(h[lo:hi]))

t1 = valley(smooth, 100, 160) # border: foreground / show-through
t2 = valley(smooth, 190, 235) # border: show-through / background

peak_front = int(np.argmax(smooth[:t1]))  # peak of t1
peak_show  = t1 + int(np.argmax(smooth[t1:t2])) # peak between t1 and t2
peak_paper = t2 + int(np.argmax(smooth[t2:])) # peak of t2

print('borders:', t1, t2)
print('peaks:', peak_front, peak_show, peak_paper)

# display the histogram with the three classes and their peaks
plt.figure(figsize=(9, 4))

# display the histogram itself: x = intensity, y = pixel count (log scale)
plt.hist(img1_gray.ravel(), bins=256, range=(0, 256), log=True, color='gray')

# the three classes as coloured bands, borders = t1, t2
plt.axvspan(0,  t1,  color='red',   alpha=0.2, label=f'foreground ({0}–{t1})')
plt.axvspan(t1, t2,  color='blue',  alpha=0.2, label=f'show-through ({t1}–{t2})')
plt.axvspan(t2, 255, color='green', alpha=0.2, label=f'background ({t2}–255)')

# the peaks as dashed lines, with their value written on top
for p in [peak_front, peak_show, peak_paper]:
    plt.axvline(p, color='k', linestyle='--', linewidth=0.8)
    plt.text(p, hist.max() * 1.3, str(p), ha='center', fontsize=8)

# axes, title, legend, safe
plt.xlim(0, 255)
plt.xlabel('Intensity Value')
plt.ylabel('Pixel Count (log scale)')
plt.title('Intensity histogram')
plt.legend(loc='upper left')
plt.savefig('hist_lab.png', dpi=300, bbox_inches='tight') 
plt.show()


# %% image 1 thresholding all text black, paper white
_, all_text   = cv2.threshold(img1_gray, t2, 255, cv2.THRESH_BINARY) # all text black
_, front_only = cv2.threshold(img1_gray, t1, 255, cv2.THRESH_BINARY) # front text only

images = [img1_gray, all_text, front_only]
titles = ['grayscale', f'all text, T = {t2}', f'front text only, T = {t1}']

fig, axes = plt.subplots(1, 3, figsize=(12, 4)) # 1 row, 3 images side by side
for ax, im, t in zip(axes, images, titles):
    ax.imshow(im, cmap='gray', vmin=0, vmax=255)
    ax.set_title(t)
    ax.axis('off')
plt.tight_layout()
plt.savefig('fig_thresholds.png', dpi=150) 
plt.show()

cv2.imwrite('all_text.png', all_text)
cv2.imwrite('front_only.png', front_only)


# %% image 2
img2 = cv2.imread(img_dir + 'postcardC2.png')

# %% image 3 greyscale conversion
img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# %% image 2 display greyscale 
plt.figure(figsize=(6, 6))
plt.imshow(img2_gray, cmap = 'gray', vmin = 0, vmax = 255)
plt.title('grayscale image')
plt.axis('off')
plt.show()
cv2.imwrite('gray_img2.png', img2_gray)


# %% image 2 display intensity histogram

# cut into patches and measure their median and 5–95 % range
plt.figure(figsize=(10, 7))
plt.imshow(img2_gray, cmap='gray', vmin=0, vmax=255)
plt.title('postcard, gray (axes on, to pick patches)')
plt.show()

def patch_stats(name, y0, y1, x0, x1):
    p = img2_gray[y0:y1, x0:x1]
    print(name, 'median', np.median(p), '| 5–95 %:', np.percentile(p, [5, 95]))

patches = {                           
    'paper':       (440, 470, 270, 370),
    'handwriting': (310, 360, 520, 640),
    'print/stamp': (100, 220, 600, 710),
    'print line':  (400, 410, 470, 730),
}
colors = ['green', 'blue', 'red', 'orange']

plt.figure(figsize=(10, 7))
plt.imshow(img2_gray, cmap='gray', vmin=0, vmax=255)
for (name, (y0, y1, x0, x1)), c in zip(patches.items(), colors):
    plt.gca().add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=c, linewidth=2))
    plt.text(x0, y0 - 5, name, color=c, fontsize=9)
plt.title('postcard: measurement patches')
plt.savefig('img2_patches.png', dpi=150)
plt.show()

for name, (y0, y1, x0, x1) in patches.items():
    p = img2_gray[y0:y1, x0:x1]
    print(f'{name:12s} median {np.median(p):5.1f} | 5 %: {np.percentile(p, 5):5.1f} | 95 %: {np.percentile(p, 95):5.1f}')

# %% image 2 labelled histogram 
def ink_pixels(name, paper_lo):
    """Pixels of a patch that are darker than paper (= the ink itself)."""
    y0, y1, x0, x1 = patches[name]
    p = img2_gray[y0:y1, x0:x1].ravel()
    return p[p < paper_lo]

# border 1: background starts where paper starts (5 % value of the paper patch)
y0, y1, x0, x1 = patches['paper']
b_paper = int(np.percentile(img2_gray[y0:y1, x0:x1], 5))

# typical gray value of each ink (median of its ink pixels)
hand  = np.median(ink_pixels('handwriting', b_paper))
print_ = np.median(np.r_[ink_pixels('print/stamp', b_paper), ink_pixels('print line', b_paper)])

# border 2: halfway between the two inks
b_ink = int((hand + print_) / 2)
print('handwriting median', hand, '| print/stamp median', print_, '| borders', b_ink, b_paper)

plt.figure(figsize=(9, 4))
plt.hist(img2_gray.ravel(), bins=256, range=(0, 256), log=True, color='gray')
plt.axvspan(0, b_ink, color='red', alpha=0.2, label=f'print/stamp (0–{b_ink})')
plt.axvspan(b_ink, b_paper, color='blue', alpha=0.2, label=f'handwritting ({b_ink}–{b_paper})')
plt.axvspan(b_paper, 255, color='green', alpha=0.2, label=f'background ({b_paper}–255)')
plt.xlim(0, 255)
plt.xlabel('Intensity Value')
plt.ylabel('Pixel Count (log scale)')
plt.title('Intensity histogram')
plt.legend(loc='upper left')
plt.savefig('hist2_lab.png', dpi=150) 
plt.show()


# %% image 2 linear contrast stretch
p_min, p_max = img2_gray.min(), img2_gray.max()
print('range before:', p_min, p_max)

stretched = (img2_gray.astype(float) - 27) * 255 / (157 - 27)
stretched = np.clip(stretched, 0, 255).astype(np.uint8)

print('range after:', stretched.min(), stretched.max())

# %% image 2 show the result and histogram
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

axes[0].imshow(img2_gray, cmap='gray', vmin=0, vmax=255)
axes[0].set_title('grayscale (27–157)'); axes[0].axis('off')

axes[1].imshow(stretched, cmap='gray', vmin=0, vmax=255)
axes[1].set_title('contrast stretched (0–255)'); axes[1].axis('off')

axes[2].hist(stretched.ravel(), bins=256, range=(0, 256), log=True, color='gray')
axes[2].set_xlim(0, 255)
axes[2].set_xlabel('Intensity Value'); axes[2].set_ylabel('Pixel Count (log scale)')
axes[2].set_title('Intensity histogram (stretched)')

plt.tight_layout()
plt.savefig('fig2_stretched.png', dpi=150)
plt.show()

cv2.imwrite('img2_streched.png', stretched)

# %% image 3, grayscale conversion, display and save
img3 = cv2.imread(img_dir + 'typed_text.png')

img3_gray = cv2.cvtColor(img3, cv2.COLOR_BGR2GRAY)
plt.figure(figsize=(6, 6))
plt.imshow(img3_gray, cmap = 'gray', vmin = 0, vmax = 255)
plt.title('grayscale image 3')
plt.axis('off')
plt.show()
cv2.imwrite('gray_img3.png', img3_gray)

# %% image 3 thresholding 
T, bw = cv2.threshold(img3_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
print('Otsu threshold:', T)

plt.figure(figsize=(10, 4))
plt.imshow(bw, cmap='gray')
plt.title(f'typed_text.png, threshold T = {T:.0f} (text white)')
plt.axis('off')
plt.savefig('img3_threshold.png', dpi=150)
plt.show()

# %% image 3 connected components (8-connectivity)
n_labels, labels = cv2.connectedComponents(bw, connectivity= 8)

print('n_labels:', n_labels)
print('labels:', labels.shape, labels.dtype, labels.min(), labels.max())
print('number of components:', n_labels - 1)   # 191

# %% image 3 random colors for each label
rng = np.random.default_rng(0) # fixed seed: same colours every run
colors = rng.integers(0, 256, size=(n_labels, 3), dtype=np.uint8) # one random RGB colour per label
colors[0] = 0 # label 0 = background → black
colored = colors[labels] # look up each pixel's colour by its label

plt.figure(figsize=(12, 5))
plt.imshow(colored)
plt.title(f'Characters: {n_labels - 1} connected components (8-connectivity)')
plt.axis('off')
plt.savefig('img3_components.png', dpi=150)
plt.show()

# %% image 3 visualising the axes
plt.figure(figsize=(12, 5))
plt.imshow(colored)
plt.title('Characters (axes on, to estimate size)')
plt.grid(True, alpha=0.3) # to read sizes
plt.savefig('img3_axes.png', dpi=150)
plt.show()

# %% image 3 dilatation words
kh, kw = 5, 7  # your chosen kernel
words = cv2.dilate(bw, np.ones((kh, kw), np.uint8))
n_w, labels_w = cv2.connectedComponents(words, connectivity=8)

colors_w = rng.integers(0, 256, size=(n_w, 3), dtype=np.uint8)
colors_w[0] = 0
plt.figure(figsize=(12, 5))
plt.imshow(colors_w[labels_w])
plt.title(f'Words: {n_w - 1} connected components (kernel {kh}x{kw}, 8-connectivity)')
plt.axis('off')
plt.savefig('img3_words.png', dpi=150)
plt.show()

# %% image 3 dilation lines
kh, kw = 3, 25
lines = cv2.dilate(bw, np.ones((kh, kw), np.uint8))
n_l, labels_l = cv2.connectedComponents(lines, connectivity=8)

colors_l = rng.integers(0, 256, size=(n_l, 3), dtype=np.uint8)
colors_l[0] = 0
plt.figure(figsize=(12, 5))
plt.imshow(colors_l[labels_l])
plt.title(f'Lines: {n_l - 1} connected components (kernel {kh}x{kw}, 8-connectivity)')
plt.axis('off')
plt.savefig('img3_lines.png', dpi=150)
plt.show()

# %% image 4, grayscale conversion, display and save
img4 = cv2.imread(img_dir + 'BL_Royal_Vincent_of_Beauvais.jpg')

crop4 = img4[5810:6150, 2925:4560]   # task: x 2925:4560, y 5810:6150
img4_gray = cv2.cvtColor(crop4, cv2.COLOR_BGR2GRAY)

plt.figure(figsize=(12, 4))
plt.imshow(cv2.cvtColor(crop4, cv2.COLOR_BGR2RGB))
plt.title('BL Royal (crop)')
plt.axis('off')
plt.show()

# %% image 4 count and colour connected components
def show_components(bw, kh, kw, title, fname):
    """Dilate bw with a kh x kw kernel (0 = no dilation), label with 8-connectivity, show in random colours."""
    img = cv2.dilate(bw, np.ones((kh, kw), np.uint8)) if kh > 0 else bw
    n, labels = cv2.connectedComponents(img, connectivity=8)
    colors = np.random.default_rng(0).integers(0, 256, size=(n, 3), dtype=np.uint8)
    colors[0] = 0
    plt.figure(figsize=(12, 4))
    plt.imshow(colors[labels])
    plt.title(f'{title}: {n - 1} components (kernel {kh}x{kw}, 8-connectivity)')
    plt.axis('off')
    plt.savefig(fname, dpi=150)
    plt.show()
    return n - 1

# %% image 4 threshold (text white)
T4, bw4 = cv2.threshold(img4_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
print('Otsu T:', T4)
plt.figure(figsize=(12, 4)); plt.imshow(bw4, cmap='gray')
plt.title(f'BL Royal, threshold T = {T4:.0f}'); plt.axis('off')
plt.savefig('img4_threshold.png', dpi=150); plt.show()

# %% image 4 characters
n4 = show_components(bw4, 0, 0, 'BL Royal characters', 'img4_chars.png')

# %% image 4 dilatation words
show_components(bw4, 10, 16, 'BL Royal words', 'img4_words.png')

# %% image 4 dilatation lines
show_components(bw4, 10, 40, 'BL Royal lines', 'img4_lines.png')

# %% image 4 save cropped, grayscale and thresholded images
cv2.imwrite('img4_crop.png', crop4)
cv2.imwrite('img4_gray.png', img4_gray)
cv2.imwrite('img4_threshold.png', bw4)


# %% image 5, grayscale conversion, display and save
img5 = cv2.imread(img_dir + 'Joshua096Obverse.png')
crop5 = img5[730:890, 1010:1690]     
img5_gray = cv2.cvtColor(crop5, cv2.COLOR_BGR2GRAY)  

cv2.imwrite('img5_crop.png', crop5)      
cv2.imwrite('img5_gray.png', img5_gray) 
cv2.imwrite('img5_threshold.png', bw5)


T5, bw5 = cv2.threshold(img5_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
print('Otsu T:', T5)

fig, axes = plt.subplots(2, 1, figsize=(12, 5))
axes[0].imshow(cv2.cvtColor(crop5, cv2.COLOR_BGR2RGB)); axes[0].set_title('image 5 crop'); axes[0].axis('off')
axes[1].imshow(bw5, cmap='gray'); axes[1].set_title(f'image 5 threshold T = {T5:.0f}'); axes[1].axis('off')
plt.tight_layout(); 
plt.show()


# %% image 5 dilatation characters
n5 = show_components(bw5, 0, 0, 'image 5 characters', 'img5_chars.png')

# %% image 5 remove noise
n, labels, stats, _ = cv2.connectedComponentsWithStats(bw5, connectivity=8)
areas = stats[:, cv2.CC_STAT_AREA] # number of pixels in each component

min_area = 25                      # components smaller than this are treated as noise
keep = areas >= min_area
keep[0] = False                    # label 0 = background, never keep

bw5_clean = np.where(keep[labels], 255, 0).astype(np.uint8)
print('components before:', n - 1, '| after cleaning:', keep.sum())

fig, axes = plt.subplots(2, 1, figsize=(12, 5))
axes[0].imshow(bw5, cmap='gray');       axes[0].set_title('threshold');                     axes[0].axis('off')
axes[1].imshow(bw5_clean, cmap='gray'); axes[1].set_title(f'small components removed (< {min_area} px)'); axes[1].axis('off')
plt.tight_layout(); plt.savefig('img_clean.png', dpi=150); plt.show()


# %% image 5 dilatation words
show_components(bw5_clean, 3, 8, 'Joshua words (cleaned)', 'img5_words.png')

# %% image 5 dilatation lines
show_components(bw5_clean, 1, 30, 'Joshua lines (cleaned)', 'img5_lines_1x30.png')



# %%
