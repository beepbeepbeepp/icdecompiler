module {
  func.func @har_model(%input: tensor<1x512x3xi8>, %conv1_w: tensor<16x1x15x3xi8>, %conv1_b: tensor<16xi32>, %conv2_w: tensor<32x1x7x16xi8>, %conv2_b: tensor<32xi32>, %conv3_w: tensor<64x1x3x32xi8>, %conv3_b: tensor<64xi32>, %fc1_w: tensor<1x64x32xi8>, %fc1_b: tensor<32xi32>, %fc2_w: tensor<1x32x4xi8>, %fc2_b: tensor<4xi32>, %out: memref<1x4xi8>) {
    %s1 = tosa.const_shape {values = dense<[1, 1, 512, 3]> : tensor<4xindex>} : () -> !tosa.shape<4>
    %v2 = tosa.reshape %input, %s1 : (tensor<1x512x3xi8>, !tosa.shape<4>) -> tensor<1x1x512x3xi8>
    %c3 = "tosa.const"() {values = dense<-8> : tensor<1xi8>} : () -> tensor<1xi8>
    %c4 = "tosa.const"() {values = dense<0> : tensor<1xi8>} : () -> tensor<1xi8>
    %a5 = tosa.conv2d %v2, %conv1_w, %conv1_b, %c3, %c4 { acc_type = i32, dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 6, 7>, stride = array<i64: 1, 2> } : (tensor<1x1x512x3xi8>, tensor<16x1x15x3xi8>, tensor<16xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x256x16xi32>
    %c6 = "tosa.const"() {values = dense<[1112281741, 2074679821, 2091616258, 1582152483, 1911933982, 1521272147, 1110744069, 1699089266, 1910484989, 1890344131, 1963073269, 1499455161, 1117216755, 1704859301, 1901998517, 1390421503]> : tensor<16xi32>} : () -> tensor<16xi32>
    %c7 = "tosa.const"() {values = dense<[38, 39, 39, 39, 39, 39, 38, 39, 39, 39, 39, 39, 38, 39, 39, 39]> : tensor<16xi8>} : () -> tensor<16xi8>
    %c8 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c9 = "tosa.const"() {values = dense<-128> : tensor<1xi8>} : () -> tensor<1xi8>
    %r10 = tosa.rescale %a5, %c6, %c7, %c8, %c9 { scale32 = true, rounding_mode = #tosa.rounding_mode<DOUBLE_ROUND>, per_channel = true, input_unsigned = false, output_unsigned = false } : (tensor<1x1x256x16xi32>, tensor<16xi32>, tensor<16xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x1x256x16xi8>
    %v11 = tosa.clamp %r10 { min_val = -128 : i8, max_val = 127 : i8 } : (tensor<1x1x256x16xi8>) -> tensor<1x1x256x16xi8>
    %s12 = tosa.const_shape {values = dense<[1, 256, 16]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v13 = tosa.reshape %v11, %s12 : (tensor<1x1x256x16xi8>, !tosa.shape<3>) -> tensor<1x256x16xi8>
    %s14 = tosa.const_shape {values = dense<[1, 1, 256, 16]> : tensor<4xindex>} : () -> !tosa.shape<4>
    %v15 = tosa.reshape %v13, %s14 : (tensor<1x256x16xi8>, !tosa.shape<4>) -> tensor<1x1x256x16xi8>
    %v16 = tosa.max_pool2d %v15 { kernel = array<i64: 1, 2>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 2> } : (tensor<1x1x256x16xi8>) -> tensor<1x1x128x16xi8>
    %s17 = tosa.const_shape {values = dense<[1, 128, 16]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v18 = tosa.reshape %v16, %s17 : (tensor<1x1x128x16xi8>, !tosa.shape<3>) -> tensor<1x128x16xi8>
    %s19 = tosa.const_shape {values = dense<[1, 1, 128, 16]> : tensor<4xindex>} : () -> !tosa.shape<4>
    %v20 = tosa.reshape %v18, %s19 : (tensor<1x128x16xi8>, !tosa.shape<4>) -> tensor<1x1x128x16xi8>
    %c21 = "tosa.const"() {values = dense<-128> : tensor<1xi8>} : () -> tensor<1xi8>
    %c22 = "tosa.const"() {values = dense<0> : tensor<1xi8>} : () -> tensor<1xi8>
    %a23 = tosa.conv2d %v20, %conv2_w, %conv2_b, %c21, %c22 { acc_type = i32, dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 2, 3>, stride = array<i64: 1, 2> } : (tensor<1x1x128x16xi8>, tensor<32x1x7x16xi8>, tensor<32xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x64x32xi32>
    %c24 = "tosa.const"() {values = dense<[1698087857, 1670510023, 1869491191, 1087388958, 1076496903, 1380294647, 1721849973, 1260775166, 1765895417, 1215056156, 2064099354, 1380977263, 1495101518, 1811592281, 1907348794, 1641395389, 2127433767, 2049666575, 1129069092, 1953631784, 1456219625, 2035338197, 1554738485, 2049185215, 1603152674, 1340838432, 1221530793, 2051702744, 2014697500, 1909175189, 1904852315, 1715078806]> : tensor<32xi32>} : () -> tensor<32xi32>
    %c25 = "tosa.const"() {values = dense<[39, 39, 39, 38, 38, 38, 39, 38, 39, 38, 39, 38, 40, 39, 39, 39, 39, 39, 38, 39, 38, 39, 38, 39, 38, 38, 38, 39, 39, 39, 39, 39]> : tensor<32xi8>} : () -> tensor<32xi8>
    %c26 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c27 = "tosa.const"() {values = dense<-128> : tensor<1xi8>} : () -> tensor<1xi8>
    %r28 = tosa.rescale %a23, %c24, %c25, %c26, %c27 { scale32 = true, rounding_mode = #tosa.rounding_mode<DOUBLE_ROUND>, per_channel = true, input_unsigned = false, output_unsigned = false } : (tensor<1x1x64x32xi32>, tensor<32xi32>, tensor<32xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x1x64x32xi8>
    %v29 = tosa.clamp %r28 { min_val = -128 : i8, max_val = 127 : i8 } : (tensor<1x1x64x32xi8>) -> tensor<1x1x64x32xi8>
    %s30 = tosa.const_shape {values = dense<[1, 64, 32]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v31 = tosa.reshape %v29, %s30 : (tensor<1x1x64x32xi8>, !tosa.shape<3>) -> tensor<1x64x32xi8>
    %s32 = tosa.const_shape {values = dense<[1, 1, 64, 32]> : tensor<4xindex>} : () -> !tosa.shape<4>
    %v33 = tosa.reshape %v31, %s32 : (tensor<1x64x32xi8>, !tosa.shape<4>) -> tensor<1x1x64x32xi8>
    %v34 = tosa.max_pool2d %v33 { kernel = array<i64: 1, 2>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 2> } : (tensor<1x1x64x32xi8>) -> tensor<1x1x32x32xi8>
    %s35 = tosa.const_shape {values = dense<[1, 32, 32]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v36 = tosa.reshape %v34, %s35 : (tensor<1x1x32x32xi8>, !tosa.shape<3>) -> tensor<1x32x32xi8>
    %s37 = tosa.const_shape {values = dense<[1, 1, 32, 32]> : tensor<4xindex>} : () -> !tosa.shape<4>
    %v38 = tosa.reshape %v36, %s37 : (tensor<1x32x32xi8>, !tosa.shape<4>) -> tensor<1x1x32x32xi8>
    %c39 = "tosa.const"() {values = dense<-128> : tensor<1xi8>} : () -> tensor<1xi8>
    %c40 = "tosa.const"() {values = dense<0> : tensor<1xi8>} : () -> tensor<1xi8>
    %a41 = tosa.conv2d %v38, %conv3_w, %conv3_b, %c39, %c40 { acc_type = i32, dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 1, 1>, stride = array<i64: 1, 1> } : (tensor<1x1x32x32xi8>, tensor<64x1x3x32xi8>, tensor<64xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x32x64xi32>
    %c42 = "tosa.const"() {values = dense<[1556488641, 1282596200, 1450541093, 1839125922, 1132458583, 1141143291, 1358962854, 1259954155, 1329484621, 1984581004, 2109714079, 1101164534, 1120409239, 1399839619, 1478779009, 1571816237, 2078544840, 2028769093, 2036470583, 1421138832, 1241187054, 1107925117, 1343337242, 1775601832, 1301998199, 1946558272, 1744824472, 1819265313, 1078035573, 1101035912, 1228818868, 1490346056, 2043726222, 1593940714, 1878069249, 1707291149, 2038178016, 1116291057, 1598529899, 1698724943, 1112251045, 2068364770, 1645447213, 1168555796, 1897976790, 1662065136, 2038601722, 1815103205, 1246585371, 1185664596, 1810687667, 1075511895, 1155512527, 2016206801, 1115519324, 1093044913, 2012935369, 1448379449, 1538007530, 2144533284, 1084615909, 1629241408, 1798743846, 1532715102]> : tensor<64xi32>} : () -> tensor<64xi32>
    %c43 = "tosa.const"() {values = dense<[39, 38, 38, 39, 39, 38, 39, 38, 39, 39, 39, 38, 38, 39, 39, 39, 39, 39, 39, 39, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 38, 39, 39, 39, 39, 39, 39, 39, 39, 39, 38, 39, 39, 38, 39, 39, 39, 39, 38, 38, 39, 38, 39, 39, 38, 39, 39, 39, 39, 39, 38, 38, 40, 38]> : tensor<64xi8>} : () -> tensor<64xi8>
    %c44 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c45 = "tosa.const"() {values = dense<-128> : tensor<1xi8>} : () -> tensor<1xi8>
    %r46 = tosa.rescale %a41, %c42, %c43, %c44, %c45 { scale32 = true, rounding_mode = #tosa.rounding_mode<DOUBLE_ROUND>, per_channel = true, input_unsigned = false, output_unsigned = false } : (tensor<1x1x32x64xi32>, tensor<64xi32>, tensor<64xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x1x32x64xi8>
    %v47 = tosa.clamp %r46 { min_val = -128 : i8, max_val = 127 : i8 } : (tensor<1x1x32x64xi8>) -> tensor<1x1x32x64xi8>
    %s48 = tosa.const_shape {values = dense<[1, 32, 64]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v49 = tosa.reshape %v47, %s48 : (tensor<1x1x32x64xi8>, !tosa.shape<3>) -> tensor<1x32x64xi8>
    %v50 = tosa.cast %v49 : (tensor<1x32x64xi8>) -> tensor<1x32x64xi32>
    %a51 = tosa.reduce_sum %v50 {axis = 1 : i32} : (tensor<1x32x64xi32>) -> tensor<1x1x64xi32>
    %c52 = "tosa.const"() {values = dense<-4096> : tensor<1x1x1xi32>} : () -> tensor<1x1x1xi32>
    %a53 = tosa.sub %a51, %c52 : (tensor<1x1x64xi32>, tensor<1x1x1xi32>) -> tensor<1x1x64xi32>
    %c54 = "tosa.const"() {values = dense<1415597775> : tensor<1xi32>} : () -> tensor<1xi32>
    %c55 = "tosa.const"() {values = dense<33> : tensor<1xi8>} : () -> tensor<1xi8>
    %c56 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c57 = "tosa.const"() {values = dense<-128> : tensor<1xi8>} : () -> tensor<1xi8>
    %r58 = tosa.rescale %a53, %c54, %c55, %c56, %c57 { scale32 = true, rounding_mode = #tosa.rounding_mode<DOUBLE_ROUND>, per_channel = false, input_unsigned = false, output_unsigned = false } : (tensor<1x1x64xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x1x64xi8>
    %s59 = tosa.const_shape {values = dense<[1, 64]> : tensor<2xindex>} : () -> !tosa.shape<2>
    %v60 = tosa.reshape %r58, %s59 : (tensor<1x1x64xi8>, !tosa.shape<2>) -> tensor<1x64xi8>
    %s61 = tosa.const_shape {values = dense<[1, 1, 64]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v62 = tosa.reshape %v60, %s61 : (tensor<1x64xi8>, !tosa.shape<3>) -> tensor<1x1x64xi8>
    %c63 = "tosa.const"() {values = dense<-128> : tensor<1xi8>} : () -> tensor<1xi8>
    %c64 = "tosa.const"() {values = dense<0> : tensor<1xi8>} : () -> tensor<1xi8>
    %a65 = tosa.matmul %v62, %fc1_w, %c63, %c64 : (tensor<1x1x64xi8>, tensor<1x64x32xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x32xi32>
    %s66 = tosa.const_shape {values = dense<[1, 1, 32]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v67 = tosa.reshape %fc1_b, %s66 : (tensor<32xi32>, !tosa.shape<3>) -> tensor<1x1x32xi32>
    %a68 = tosa.add %a65, %v67 : (tensor<1x1x32xi32>, tensor<1x1x32xi32>) -> tensor<1x1x32xi32>
    %s69 = tosa.const_shape {values = dense<[1, 32]> : tensor<2xindex>} : () -> !tosa.shape<2>
    %v70 = tosa.reshape %a68, %s69 : (tensor<1x1x32xi32>, !tosa.shape<2>) -> tensor<1x32xi32>
    %c71 = "tosa.const"() {values = dense<[1340263547, 1601737968, 1764798188, 1610401602, 1555765026, 1462560932, 1210314882, 1591183099, 1546101986, 1219307829, 1620981182, 1085883588, 1813578758, 1358738489, 1314303128, 1701608069, 2059215696, 1322704407, 1248663474, 1303295611, 1447981511, 1807709286, 1606563791, 1392998827, 1316417061, 1774344921, 1211899962, 1499212355, 1449422613, 1216989619, 1438447947, 1121743951]> : tensor<32xi32>} : () -> tensor<32xi32>
    %c72 = "tosa.const"() {values = dense<[40, 40, 40, 41, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 41, 40, 40, 40, 40, 41, 41, 40, 40, 40, 40, 40, 40, 40, 41, 40]> : tensor<32xi8>} : () -> tensor<32xi8>
    %c73 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c74 = "tosa.const"() {values = dense<-128> : tensor<1xi8>} : () -> tensor<1xi8>
    %r75 = tosa.rescale %v70, %c71, %c72, %c73, %c74 { scale32 = true, rounding_mode = #tosa.rounding_mode<DOUBLE_ROUND>, per_channel = true, input_unsigned = false, output_unsigned = false } : (tensor<1x32xi32>, tensor<32xi32>, tensor<32xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x32xi8>
    %v76 = tosa.clamp %r75 { min_val = -128 : i8, max_val = 127 : i8 } : (tensor<1x32xi8>) -> tensor<1x32xi8>
    %s77 = tosa.const_shape {values = dense<[1, 1, 32]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v78 = tosa.reshape %v76, %s77 : (tensor<1x32xi8>, !tosa.shape<3>) -> tensor<1x1x32xi8>
    %c79 = "tosa.const"() {values = dense<-128> : tensor<1xi8>} : () -> tensor<1xi8>
    %c80 = "tosa.const"() {values = dense<0> : tensor<1xi8>} : () -> tensor<1xi8>
    %a81 = tosa.matmul %v78, %fc2_w, %c79, %c80 : (tensor<1x1x32xi8>, tensor<1x32x4xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x4xi32>
    %s82 = tosa.const_shape {values = dense<[1, 1, 4]> : tensor<3xindex>} : () -> !tosa.shape<3>
    %v83 = tosa.reshape %fc2_b, %s82 : (tensor<4xi32>, !tosa.shape<3>) -> tensor<1x1x4xi32>
    %a84 = tosa.add %a81, %v83 : (tensor<1x1x4xi32>, tensor<1x1x4xi32>) -> tensor<1x1x4xi32>
    %s85 = tosa.const_shape {values = dense<[1, 4]> : tensor<2xindex>} : () -> !tosa.shape<2>
    %v86 = tosa.reshape %a84, %s85 : (tensor<1x1x4xi32>, !tosa.shape<2>) -> tensor<1x4xi32>
    %c87 = "tosa.const"() {values = dense<[1147040630, 1288448682, 2145581135, 1698747304]> : tensor<4xi32>} : () -> tensor<4xi32>
    %c88 = "tosa.const"() {values = dense<[39, 39, 40, 40]> : tensor<4xi8>} : () -> tensor<4xi8>
    %c89 = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
    %c90 = "tosa.const"() {values = dense<-16> : tensor<1xi8>} : () -> tensor<1xi8>
    %r91 = tosa.rescale %v86, %c87, %c88, %c89, %c90 { scale32 = true, rounding_mode = #tosa.rounding_mode<DOUBLE_ROUND>, per_channel = true, input_unsigned = false, output_unsigned = false } : (tensor<1x4xi32>, tensor<4xi32>, tensor<4xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x4xi8>
    bufferization.materialize_in_destination %r91 in restrict writable %out : (tensor<1x4xi8>, memref<1x4xi8>) -> ()
    return
  }
}
