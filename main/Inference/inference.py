import numpy as np
from pynq import Overlay, allocate
from PIL import Image
import matplotlib.pyplot as plt
import time
import os
import cv2  
FRACTIONAL_BITS = 10 
SCALE = 2**FRACTIONAL_BITS

H_IN, W_IN, C_IN = 4, 4, 32
H_OUT, W_OUT, C_OUT = 4, 4, 32 
EXPECTED_WEIGHTS = 4192
TARGET_CLASS_ID = 27    

def to_fixed(arr): return (arr * SCALE).astype(np.int32)
def to_float(arr): return arr.astype(np.float32) / SCALE

ol = Overlay("pvm.bit")
pvm_ip = ol.unet_pvm_top_0 

in_buf = allocate(shape=(H_IN * W_IN * C_IN,), dtype=np.int32)
out_buf = allocate(shape=(H_OUT * W_OUT * C_OUT,), dtype=np.int32)
w_buf = allocate(shape=(EXPECTED_WEIGHTS,), dtype=np.int32)

# --- 3. ASSET PREPARATION ---
def load_assets(bin_path, jpg_path):
    # Slice exactly the projection weights needed
    all_w = np.fromfile(bin_path, dtype=np.float32)
    w_buf[:] = to_fixed(all_w[:EXPECTED_WEIGHTS])
    w_buf.flush()
    
    # Input image preprocessing (4x4)
    raw_img = Image.open(jpg_path).convert('RGB')
    resized = raw_img.resize((W_IN, H_IN))
    img_data = np.array(resized).astype(np.float32) / 255.0
    
    tensor = np.zeros((H_IN * W_IN, C_IN), dtype=np.float32)
    tensor[:, :3] = img_data.reshape(-1, 3)
    in_buf[:] = to_fixed(tensor.flatten())
    in_buf.flush()

# --- 4. HARDWARE EXECUTION ---
def run_pvm():
    # Handle 64-bit addressing for Kria K26
    pvm_ip.write(0x10, in_buf.device_address & 0xFFFFFFFF)
    pvm_ip.write(0x14, in_buf.device_address >> 32)
    pvm_ip.write(0x1c, out_buf.device_address & 0xFFFFFFFF)
    pvm_ip.write(0x20, out_buf.device_address >> 32)
    pvm_ip.write(0x28, w_buf.device_address & 0xFFFFFFFF)
    pvm_ip.write(0x2c, w_buf.device_address >> 32)

    start = time.time()
    pvm_ip.write(0x00, 0x01) # Start
    while not (pvm_ip.read(0x00) & 0x2): pass # Wait
    
    print(f"[INFO] Hardware Latency: {(time.time() - start) * 1000:.4f} ms")
    out_buf.invalidate()
    return to_float(out_buf)


try:
    load_assets("weights.bin", "Frame5.jpg")
    raw_results = run_pvm()
    output_matrix = raw_results.reshape((H_OUT, W_OUT, C_OUT))
    print(raw_results)
   
    soft_map = output_matrix[:, :, TARGET_CLASS_ID].astype(np.float32)
    

    s_min, s_max = soft_map.min(), soft_map.max()
    if s_max > s_min:
        norm_map = (soft_map - s_min) / (s_max - s_min)
    else:
        norm_map = soft_map

    
    high_res = cv2.resize(norm_map, (256, 256), interpolation=cv2.INTER_CUBIC)

  
    smooth_mask = cv2.GaussianBlur(high_res, (21, 21), 0)


    _, final_mask = cv2.threshold((smooth_mask * 255).astype(np.uint8), 127, 255, cv2.THRESH_BINARY_INV)

    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.imshow(norm_map, cmap='hot', interpolation='nearest')
    plt.title("4x4 Probability")
    
    plt.subplot(1, 3, 2)
    plt.imshow(smooth_mask, cmap='magma')
    plt.title("Interpolated Gradient")
    
    plt.subplot(1, 3, 3)
    plt.imshow(final_mask, cmap='gray')
    plt.title("Final Organic Mask")
    
    plt.tight_layout()
    plt.show()

    # Save the result
    cv2.imwrite("pvm_reconstructed_mask5.jpg", final_mask)
    print("[SUCCESS] High-resolution mask saved as pvm_reconstructed_mask.jpg")

finally:
    in_buf.close()
    out_buf.close()
    w_buf.close()