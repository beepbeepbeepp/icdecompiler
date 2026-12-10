module {
  func.func @har_model(%input: tensor<1x1x512x3xi16>, %conv1_w: tensor<16x1x15x3xi16>, %conv1_b: tensor<16xi32>, %conv2_w: tensor<32x1x7x16xi16>, %conv2_b: tensor<32xi32>, %conv3_w: tensor<64x1x3x32xi16>, %conv3_b: tensor<64xi32>, %fc1_w: tensor<1x64x32xi16>, %fc1_b: tensor<32xi32>, %fc2_w: tensor<1x32x4xi16>, %fc2_b: tensor<4xi32>, %out: memref<1x1x4xi16>) {
    %c1 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %c2 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %a3 = tosa.conv2d %input, %conv1_w, %conv1_b, %c1, %c2 { acc_type = i32, dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 6, 7>, stride = array<i64: 1, 2> } : (tensor<1x1x512x3xi16>, tensor<16x1x15x3xi16>, tensor<16xi32>, tensor<1xi16>, tensor<1xi16>) -> tensor<1x1x256x16xi32>
    %c4 = "tosa.const"() {values = dense<1073741824> : tensor<1xi32>} : () -> tensor<1xi32>
    %c5 = "tosa.const"() {values = dense<38> : tensor<1xi8>} : () -> tensor<1xi8>
    %c6 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c7 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %r8 = tosa.rescale %a3, %c4, %c5, %c6, %c7 { scale32 = true, rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>, per_channel = false, input_unsigned = false, output_unsigned = false } : (tensor<1x1x256x16xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi16>) -> tensor<1x1x256x16xi16>
    %v9 = tosa.clamp %r8 { min_val = 0 : i16, max_val = 32767 : i16 } : (tensor<1x1x256x16xi16>) -> tensor<1x1x256x16xi16>
    %v10 = tosa.max_pool2d %v9 { kernel = array<i64: 1, 2>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 2> } : (tensor<1x1x256x16xi16>) -> tensor<1x1x128x16xi16>
    %c11 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %c12 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %a13 = tosa.conv2d %v10, %conv2_w, %conv2_b, %c11, %c12 { acc_type = i32, dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 2, 3>, stride = array<i64: 1, 2> } : (tensor<1x1x128x16xi16>, tensor<32x1x7x16xi16>, tensor<32xi32>, tensor<1xi16>, tensor<1xi16>) -> tensor<1x1x64x32xi32>
    %c14 = "tosa.const"() {values = dense<1073741824> : tensor<1xi32>} : () -> tensor<1xi32>
    %c15 = "tosa.const"() {values = dense<38> : tensor<1xi8>} : () -> tensor<1xi8>
    %c16 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c17 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %r18 = tosa.rescale %a13, %c14, %c15, %c16, %c17 { scale32 = true, rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>, per_channel = false, input_unsigned = false, output_unsigned = false } : (tensor<1x1x64x32xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi16>) -> tensor<1x1x64x32xi16>
    %v19 = tosa.clamp %r18 { min_val = 0 : i16, max_val = 32767 : i16 } : (tensor<1x1x64x32xi16>) -> tensor<1x1x64x32xi16>
    %v20 = tosa.max_pool2d %v19 { kernel = array<i64: 1, 2>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 2> } : (tensor<1x1x64x32xi16>) -> tensor<1x1x32x32xi16>
    %c21 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %c22 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %a23 = tosa.conv2d %v20, %conv3_w, %conv3_b, %c21, %c22 { acc_type = i32, dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 1, 1>, stride = array<i64: 1, 1> } : (tensor<1x1x32x32xi16>, tensor<64x1x3x32xi16>, tensor<64xi32>, tensor<1xi16>, tensor<1xi16>) -> tensor<1x1x32x64xi32>
    %c24 = "tosa.const"() {values = dense<1073741824> : tensor<1xi32>} : () -> tensor<1xi32>
    %c25 = "tosa.const"() {values = dense<38> : tensor<1xi8>} : () -> tensor<1xi8>
    %c26 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c27 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %r28 = tosa.rescale %a23, %c24, %c25, %c26, %c27 { scale32 = true, rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>, per_channel = false, input_unsigned = false, output_unsigned = false } : (tensor<1x1x32x64xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi16>) -> tensor<1x1x32x64xi16>
    %v29 = tosa.clamp %r28 { min_val = 0 : i16, max_val = 32767 : i16 } : (tensor<1x1x32x64xi16>) -> tensor<1x1x32x64xi16>
    %s30 = tosa.const_shape {values = dense<[1, 32, 64]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v31 = tosa.reshape %v29, %s30 : (tensor<1x1x32x64xi16>, !tosa.shape<3>) -> tensor<1x32x64xi16>
    %v32 = tosa.cast %v31 : (tensor<1x32x64xi16>) -> tensor<1x32x64xi32>
    %a33 = tosa.reduce_sum %v32 {axis = 1 : i32} : (tensor<1x32x64xi32>) -> tensor<1x1x64xi32>
    %c34 = "tosa.const"() {values = dense<67108864> : tensor<1xi32>} : () -> tensor<1xi32>
    %c35 = "tosa.const"() {values = dense<31> : tensor<1xi8>} : () -> tensor<1xi8>
    %c36 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c37 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %r38 = tosa.rescale %a33, %c34, %c35, %c36, %c37 { scale32 = true, rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>, per_channel = false, input_unsigned = false, output_unsigned = false } : (tensor<1x1x64xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi16>) -> tensor<1x1x64xi16>
    %c39 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %c40 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %a41 = tosa.matmul %r38, %fc1_w, %c39, %c40 : (tensor<1x1x64xi16>, tensor<1x64x32xi16>, tensor<1xi16>, tensor<1xi16>) -> tensor<1x1x32xi32>
    %s42 = tosa.const_shape {values = dense<[1, 1, 32]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v43 = tosa.reshape %fc1_b, %s42 : (tensor<32xi32>, !tosa.shape<3>) -> tensor<1x1x32xi32>
    %a44 = tosa.add %a41, %v43 : (tensor<1x1x32xi32>, tensor<1x1x32xi32>) -> tensor<1x1x32xi32>
    %c45 = "tosa.const"() {values = dense<1073741824> : tensor<1xi32>} : () -> tensor<1xi32>
    %c46 = "tosa.const"() {values = dense<38> : tensor<1xi8>} : () -> tensor<1xi8>
    %c47 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c48 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %r49 = tosa.rescale %a44, %c45, %c46, %c47, %c48 { scale32 = true, rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>, per_channel = false, input_unsigned = false, output_unsigned = false } : (tensor<1x1x32xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi16>) -> tensor<1x1x32xi16>
    %v50 = tosa.clamp %r49 { min_val = 0 : i16, max_val = 32767 : i16 } : (tensor<1x1x32xi16>) -> tensor<1x1x32xi16>
    %c51 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %c52 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %a53 = tosa.matmul %v50, %fc2_w, %c51, %c52 : (tensor<1x1x32xi16>, tensor<1x32x4xi16>, tensor<1xi16>, tensor<1xi16>) -> tensor<1x1x4xi32>
    %s54 = tosa.const_shape {values = dense<[1, 1, 4]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v55 = tosa.reshape %fc2_b, %s54 : (tensor<4xi32>, !tosa.shape<3>) -> tensor<1x1x4xi32>
    %a56 = tosa.add %a53, %v55 : (tensor<1x1x4xi32>, tensor<1x1x4xi32>) -> tensor<1x1x4xi32>
    %c57 = "tosa.const"() {values = dense<1073741824> : tensor<1xi32>} : () -> tensor<1xi32>
    %c58 = "tosa.const"() {values = dense<38> : tensor<1xi8>} : () -> tensor<1xi8>
    %c59 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c60 = "tosa.const"() {values = dense<0> : tensor<1xi16>} : () -> tensor<1xi16>
    %r61 = tosa.rescale %a56, %c57, %c58, %c59, %c60 { scale32 = true, rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>, per_channel = false, input_unsigned = false, output_unsigned = false } : (tensor<1x1x4xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi16>) -> tensor<1x1x4xi16>
    bufferization.materialize_in_destination %r61 in restrict writable %out : (tensor<1x1x4xi16>, memref<1x1x4xi16>) -> ()
    return
  }
}
