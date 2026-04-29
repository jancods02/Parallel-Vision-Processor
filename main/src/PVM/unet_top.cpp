#include "unet_top.h"
#include "pvm_config.h"
#include "pvm_layer.h"
void unet_pvm_top(
    ssm_t *image_in, 
    ssm_t *mask_out, 
    ssm_t *weights
) {
    // --- 1. Interface Definitions ---
    // image_in: 4*4*32 = 512
    // mask_out: 1*1*32 = 32 (Final Decoder Output)
    // weights: (Enc5: 64*32 + 64) + (Dec2: 32*64 + 32) = 2112 + 2080 = 4192
    #pragma HLS INTERFACE m_axi port=image_in bundle=gmem0 depth=512
    #pragma HLS INTERFACE m_axi port=mask_out bundle=gmem1 depth=512
    #pragma HLS INTERFACE m_axi port=weights bundle=gmem2 depth=4192
    #pragma HLS INTERFACE s_axilite port=return

    // --- 2. Internal Buffers (Mapped to BRAM) ---
    // Encoder 4 -> 5 Buffer
    static ssm_t enc4_buf[config_enc5::seq_len * config_enc5::c_in];
    // Encoder 5 -> Decoder 2 Buffer
    static ssm_t enc5_out[config_enc5::seq_len * config_enc5::c_out];
    // Decoder 2 Output Buffer
    static ssm_t dec2_out[config_dec2::seq_len * config_dec2::c_out];
    #pragma HLS BIND_STORAGE variable=enc4_buf type=ram_1p impl=uram
    #pragma HLS BIND_STORAGE variable=enc5_out type=ram_1p impl=uram
    #pragma HLS ARRAY_PARTITION variable=enc5_out cyclic factor=4 dim=1
    #pragma HLS ARRAY_PARTITION variable=dec2_out complete // Small 1x1x32 buffer

    // --- 3. Weight Offsets & Mapping ---
    // Encoder 5 Weights
    const ssm_t *enc5_w = weights; 
    const ssm_t *enc5_b = weights + (config_enc5::c_out * config_enc5::c_in);

    // Decoder 2 Weights (Offset after Enc5 W+B)
    const int dec2_w_start = (config_enc5::c_out * config_enc5::c_in) + config_enc5::c_out;
    const ssm_t *dec2_w = weights + dec2_w_start;
    const ssm_t *dec2_b = weights + dec2_w_start + (config_dec2::c_out * config_dec2::c_in);

    // --- 4. Execution Pipeline ---
    
    // Step A: Load Encoder Input (4x4x32)
    load_input_loop: for(int i=0; i < config_enc5::seq_len * config_enc5::c_in; i++) {
        #pragma HLS PIPELINE II=1
        enc4_buf[i] = image_in[i];
    }

    // Step B: Execute PVM Encoder 5 (32 channels -> 64 channels)
    // This utilizes the quadruple parallel Mamba structure for parameter efficiency[cite: 88, 255].
    custom_pvm_layer<config_enc5>(
        enc4_buf, 
        enc5_out, 
        enc5_w, 
        enc5_b
    );

    // Step C: Execute PVM Decoder 2 (64 channels -> 32 channels)
    // Processes the bottle-neck feature (1x1 resolution per config_dec2)[cite: 117].
    custom_pvm_layer<config_dec2>(
        enc5_out, // Input from Enc5
        dec2_out, 
        dec2_w, 
        dec2_b
    );

    // Step D: Copy Final Result to Mask Output (1x1x32)
    store_output_loop: for(int i=0; i < config_dec2::seq_len * config_dec2::c_out; i++) {
        #pragma HLS PIPELINE II=1
        mask_out[i] = dec2_out[i];
    }
}