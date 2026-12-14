import math
import random

SQRT_2 = math.sqrt(2)
WIDTH_AX, HEIGHT_AX = 0, 1
HAAR_SWAP_PROBABILITY = 0.1


def apply_haar_bands_swap(fake, real=None, p=HAAR_SWAP_PROBABILITY):

    if real is None:
        return fake, False, False

    swap_basebands_p = random.random() < p
    swap_axis_p = random.random() < p

    if not swap_basebands_p and not swap_axis_p:
        return fake, False, False

    real_bands = haar_wavelet_decomposition(real)
    fake_bands = haar_wavelet_decomposition(fake)

    if swap_basebands_p:
        fake_bands[0][0] = real_bands[0][0]

    if swap_axis_p:
        for i in range(1, len(real_bands)):
            fake_bands[0][i] = real_bands[0][i]
            fake_bands[i][0] = real_bands[i][0]

    augmented_fake = haar_wavelet_composition(fake_bands)
    return augmented_fake, swap_basebands_p, swap_axis_p


def haar_wavelet_decomposition(frame):
    height_bands = haar_forward(frame, HEIGHT_AX)
    return [haar_forward(band, WIDTH_AX) for band in height_bands]

def haar_wavelet_composition(bands):
    width_bands = [haar_backward(band, WIDTH_AX) for band in bands]
    return haar_backward(width_bands, HEIGHT_AX)
    
def haar_forward(frame, axis):
    if axis != WIDTH_AX and axis != HEIGHT_AX:
        raise ValueError(f"Axis for HAAR computation can only be {WIDTH_AX} (Width) or {HEIGHT_AX} (Height)")
    
    details = []
    for level in range(3):
        even, odd = extract_haar_bands(frame, axis)

        details.append((odd - even) / SQRT_2)
        frame = (even + odd) / SQRT_2

    return [frame, details[2], details[1], details[0]]

def haar_backward(bands, axis):
    if axis != WIDTH_AX and axis != HEIGHT_AX:
        raise ValueError(f"Axis for HAAR computation can only be {WIDTH_AX} (Width) or {HEIGHT_AX} (Height)")

    low_band = bands[0]
    for band in bands[1:]:
        even = (low_band - band) / SQRT_2
        odd = (low_band + band) / SQRT_2

        low_band = compact_haar_bands(even, odd, axis)

    return low_band

def extract_haar_bands(x, axis):
    if axis == HEIGHT_AX:
        even, odd = x[..., ::2, :], x[..., 1::2, :]
    else:
        even, odd = x[..., ::2], x[..., 1::2]

    return even, odd

def compact_haar_bands(even, odd, axis):
    shape = list(even.shape)
    if axis == HEIGHT_AX:
        shape[-2] *= 2
        out = even.new_empty(shape)
        out[..., ::2, :] = even
        out[..., 1::2, :] = odd
    else:
        shape[-1] *= 2
        out = even.new_empty(shape)
        out[..., ::2] = even
        out[..., 1::2] = odd

    return out
