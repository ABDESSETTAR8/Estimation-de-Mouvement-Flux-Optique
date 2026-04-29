import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import matplotlib.pyplot as plt
import cv2


# =========================
# STEP 1: Generate video
# =========================
def generate_synthetic_video(n_frames=50, size=200, square_size=30, shift=(2, 1)):
    video = []
    x0, y0 = 50, 80

    for t in range(n_frames):
        frame = np.zeros((size, size), dtype=np.float32)
        x = min(x0 + t * shift[0], size - square_size)
        y = min(y0 + t * shift[1], size - square_size)
        frame[y:y + square_size, x:x + square_size] = 255
        noise = np.random.normal(0, 10, frame.shape)
        frame = np.clip(frame + noise, 0, 255)
        video.append(frame.astype(np.uint8))

    return video


def display_sample_frames(video):
    plt.figure(figsize=(12, 4))
    indices = [0, len(video)//4, len(video)//2, len(video)-1]

    for i, idx in enumerate(indices):
        plt.subplot(1, 4, i+1)
        plt.imshow(video[idx], cmap='gray', vmin=0, vmax=255)
        plt.title(f"Frame {idx}")
        plt.axis('off')

    plt.suptitle("Square movement over time")
    plt.tight_layout()
    plt.show()


# =========================
# STEP 2: Derivatives
# =========================
def compute_derivatives(im1, im2):
    im1 = im1.astype(np.float64)
    im2 = im2.astype(np.float64)

    Ix = cv2.Sobel(im1, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(im1, cv2.CV_64F, 0, 1, ksize=3)
    It = im2 - im1

    return Ix, Iy, It


def display_derivatives(Ix, Iy, It):
    plt.figure(figsize=(10, 3))

    for i, (data, title) in enumerate([(Ix, "Ix"), (Iy, "Iy"), (It, "It")]):
        plt.subplot(1, 3, i+1)
        plt.imshow(data, cmap='gray')
        plt.title(title)
        plt.axis('off')

    plt.tight_layout()
    plt.show()


# =========================
# STEP 3: Lucas-Kanade
# =========================
def lucas_kanade_manual(im1, im2, window_size=5):
    Ix, Iy, It = compute_derivatives(im1, im2)

    u = np.zeros(im1.shape)
    v = np.zeros(im1.shape)
    w = window_size // 2

    for y in range(w, im1.shape[0] - w):
        for x in range(w, im1.shape[1] - w):

            Ix_win = Ix[y-w:y+w+1, x-w:x+w+1].flatten()
            Iy_win = Iy[y-w:y+w+1, x-w:x+w+1].flatten()
            It_win = It[y-w:y+w+1, x-w:x+w+1].flatten()

            A = np.vstack((Ix_win, Iy_win)).T
            b = -It_win
            ATA = A.T @ A

            if np.min(np.linalg.eigvals(ATA)) < 1e-4:
                continue

            nu = np.linalg.pinv(ATA) @ (A.T @ b)
            u[y, x] = nu[0]
            v[y, x] = nu[1]

    return u, v


# =========================
# STEP 4: Farneback
# =========================
def farneback_flow(im1, im2):
    flow = cv2.calcOpticalFlowFarneback(
        im1, im2, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )
    return flow[..., 0], flow[..., 1]


# =========================
# Visualization
# =========================
def plot_flow(im, u, v, step=10, title="Flow", threshold=0.3):
    plt.figure(figsize=(6, 6))
    plt.imshow(im, cmap='gray', vmin=0, vmax=255)

    h, w = im.shape
    Y, X = np.mgrid[0:h:step, 0:w:step]
    U = u[::step, ::step]
    V = v[::step, ::step]

    magnitude = np.sqrt(U**2 + V**2)
    mask = magnitude > threshold

    plt.quiver(
        X[mask], Y[mask],
        U[mask], V[mask],
        color='red',
        angles='xy',
        scale_units='xy',
        scale=0.15,
        width=0.004,
        headwidth=4,
        headlength=5
    )

    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def plot_flow_comparison(im, u_lk, v_lk, u_fb, v_fb, step=10, threshold=0.3):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    for ax, (u, v, title) in zip(axes, [
        (u_lk, v_lk, "Lucas-Kanade (sparse)"),
        (u_fb, v_fb, "Farneback (dense)")
    ]):
        ax.imshow(im, cmap='gray', vmin=0, vmax=255)

        h, w = im.shape
        Y, X = np.mgrid[0:h:step, 0:w:step]
        U = u[::step, ::step]
        V = v[::step, ::step]

        mask = np.sqrt(U**2 + V**2) > threshold

        ax.quiver(
            X[mask], Y[mask],
            U[mask], V[mask],
            color='red',
            angles='xy',
            scale_units='xy',
            scale=0.15,
            width=0.004,
            headwidth=4,
            headlength=5
        )
        ax.set_title(title, fontsize=13)
        ax.axis('off')

    plt.suptitle("Optical Flow comparison  |  motion = (right +2, down +1)", fontsize=13)
    plt.tight_layout()
    plt.show()


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    # STEP 1
    video = generate_synthetic_video()
    print(f"[OK] Video generated: {len(video)} frames, shift=(2,1)")
    display_sample_frames(video)

    # STEP 2
    im1, im2 = video[0], video[1]
    Ix, Iy, It = compute_derivatives(im1, im2)
    print(f"[OK] Derivatives -- Ix:{Ix.shape}, Iy:{Iy.shape}, It:{It.shape}")
    display_derivatives(Ix, Iy, It)

    # STEP 3 - Lucas-Kanade (slow ~15-30s)
    print("[..] Running Lucas-Kanade, please wait...")
    u_lk, v_lk = lucas_kanade_manual(im1, im2)
    print(f"[OK] Lucas-Kanade done  (max u={u_lk.max():.2f}, max v={v_lk.max():.2f})")

    # STEP 4 - Farneback (fast)
    u_fb, v_fb = farneback_flow(im1, im2)
    print(f"[OK] Farneback done     (max u={u_fb.max():.2f}, max v={v_fb.max():.2f})")

    # Individual plots
    plot_flow(im1, u_lk, v_lk, step=10, title="Lucas-Kanade (sparse) - right +2, down +1")
    plot_flow(im1, u_fb, v_fb, step=10, title="Farneback (dense) - right +2, down +1")

    # Side-by-side comparison
    plot_flow_comparison(im1, u_lk, v_lk, u_fb, v_fb)