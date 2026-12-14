// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <FileSystem.h>

#include <QCryptographicHash>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "aicore/yolo_capi.h"
#include "common/capi_utils.hpp"
#include "common/gguf_file_io.hpp"
#include "gguf.h"

namespace {

static constexpr const char* kDownloadBase =
        "https://github.com/Asher-1/cloudViewer_downloads/releases/download/"
        "yolo_gguf_models/";

// One catalog family (release filename stem without the -<quant> suffix).
// Filenames follow the yolo_gguf_models release exactly (77 variants x 3
// quantizations = 230 gguf assets — the multilingual bridge ships f16 +
// q8_0 only —, verified against the GitHub release expanded-assets listing;
// the 77 include the 5 native reid encoders published 2026-09-19; the
// obb/sem families ship both the 640 canonical speed graphs and the
// checkpoint-native 1024 resolution rebuilds).
struct VariantInfo {
    const char* name;     // release stem ("yolov8n", "yolo26n-depth", ...)
    const char* display;  // user-facing name
    const char* task;     // GGUF yolo.task ("text" = encoder-only tower)
    int text_input;       // text-conditioned head / text encoder tower
};

static constexpr const VariantInfo kVariants[] = {
        // Closed-set detection (COCO-80).
        {"yolov8n", "YOLOv8 Nano", "detect", 0},
        {"yolov8s", "YOLOv8 Small", "detect", 0},
        {"yolov8m", "YOLOv8 Medium", "detect", 0},
        {"yolov8l", "YOLOv8 Large", "detect", 0},
        {"yolov8x", "YOLOv8 XLarge", "detect", 0},
        {"yolo26n", "YOLO26 Nano", "detect", 0},
        {"yolo26s", "YOLO26 Small", "detect", 0},
        {"yolo26m", "YOLO26 Medium", "detect", 0},
        {"yolo26l", "YOLO26 Large", "detect", 0},
        {"yolo26x", "YOLO26 XLarge", "detect", 0},
        // Absolute depth (768 input).
        {"yolo26n-depth", "YOLO26 Nano Depth", "depth", 0},
        {"yolo26s-depth", "YOLO26 Small Depth", "depth", 0},
        {"yolo26m-depth", "YOLO26 Medium Depth", "depth", 0},
        {"yolo26l-depth", "YOLO26 Large Depth", "depth", 0},
        {"yolo26x-depth", "YOLO26 XLarge Depth", "depth", 0},
        // Instance segmentation.
        {"yolov8n-seg", "YOLOv8 Nano (Seg)", "segment", 0},
        {"yolov8s-seg", "YOLOv8 Small (Seg)", "segment", 0},
        {"yolov8m-seg", "YOLOv8 Medium (Seg)", "segment", 0},
        {"yolov8l-seg", "YOLOv8 Large (Seg)", "segment", 0},
        {"yolov8x-seg", "YOLOv8 XLarge (Seg)", "segment", 0},
        {"yolo26n-seg", "YOLO26 Nano (Seg)", "segment", 0},
        {"yolo26s-seg", "YOLO26 Small (Seg)", "segment", 0},
        {"yolo26m-seg", "YOLO26 Medium (Seg)", "segment", 0},
        {"yolo26l-seg", "YOLO26 Large (Seg)", "segment", 0},
        {"yolo26x-seg", "YOLO26 XLarge (Seg)", "segment", 0},
        // Keypoints (COCO-17 person pose).
        {"yolo26n-pose", "YOLO26 Nano (Pose)", "pose", 0},
        {"yolo26s-pose", "YOLO26 Small (Pose)", "pose", 0},
        {"yolo26m-pose", "YOLO26 Medium (Pose)", "pose", 0},
        {"yolo26l-pose", "YOLO26 Large (Pose)", "pose", 0},
        {"yolo26x-pose", "YOLO26 XLarge (Pose)", "pose", 0},
        // Oriented boxes (DOTA-15); 640 canonical speed + 1024
        // checkpoint-native resolution rebuilds.
        {"yolo26n-obb", "YOLO26 Nano (OBB)", "obb", 0},
        {"yolo26s-obb", "YOLO26 Small (OBB)", "obb", 0},
        {"yolo26m-obb", "YOLO26 Medium (OBB)", "obb", 0},
        {"yolo26l-obb", "YOLO26 Large (OBB)", "obb", 0},
        {"yolo26x-obb", "YOLO26 XLarge (OBB)", "obb", 0},
        {"yolo26n-obb-1024", "YOLO26 Nano (OBB, 1024)", "obb", 0},
        {"yolo26s-obb-1024", "YOLO26 Small (OBB, 1024)", "obb", 0},
        {"yolo26m-obb-1024", "YOLO26 Medium (OBB, 1024)", "obb", 0},
        {"yolo26l-obb-1024", "YOLO26 Large (OBB, 1024)", "obb", 0},
        {"yolo26x-obb-1024", "YOLO26 XLarge (OBB, 1024)", "obb", 0},
        // Semantic segmentation (Cityscapes-19); same dual resolution as
        // the OBB family.
        {"yolo26n-sem", "YOLO26 Nano (Semantic)", "semantic", 0},
        {"yolo26s-sem", "YOLO26 Small (Semantic)", "semantic", 0},
        {"yolo26m-sem", "YOLO26 Medium (Semantic)", "semantic", 0},
        {"yolo26l-sem", "YOLO26 Large (Semantic)", "semantic", 0},
        {"yolo26x-sem", "YOLO26 XLarge (Semantic)", "semantic", 0},
        {"yolo26n-sem-1024", "YOLO26 Nano (Semantic, 1024)", "semantic", 0},
        {"yolo26s-sem-1024", "YOLO26 Small (Semantic, 1024)", "semantic", 0},
        {"yolo26m-sem-1024", "YOLO26 Medium (Semantic, 1024)", "semantic", 0},
        {"yolo26l-sem-1024", "YOLO26 Large (Semantic, 1024)", "semantic", 0},
        {"yolo26x-sem-1024", "YOLO26 XLarge (Semantic, 1024)", "semantic", 0},
        // Classification (ImageNet-1000, 224 input).
        {"yolo26n-cls", "YOLO26 Nano (Classify)", "classify", 0},
        {"yolo26s-cls", "YOLO26 Small (Classify)", "classify", 0},
        {"yolo26m-cls", "YOLO26 Medium (Classify)", "classify", 0},
        {"yolo26l-cls", "YOLO26 Large (Classify)", "classify", 0},
        {"yolo26x-cls", "YOLO26 XLarge (Classify)", "classify", 0},
        // (The legacy cls-tower ReID encoders were withdrawn 2026-09-19 in
        // favor of the native reid-yolo26{...} family below.)
        // Native ReID encoders converted from the official
        // yolo26{n,s,m,l,x}-reid.onnx assets (standalone ReID backbones with a
        // 512-d embedding head; task='reid' graphs). Authoritative encoder
        // family, published 2026-09-19; consumed through aicore/reid_capi.h.
        {"reid-yolo26n", "YOLO26 Nano ReID (official reid.onnx)", "classify",
         0},
        {"reid-yolo26s", "YOLO26 Small ReID (official reid.onnx)", "classify",
         0},
        {"reid-yolo26m", "YOLO26 Medium ReID (official reid.onnx)", "classify",
         0},
        {"reid-yolo26l", "YOLO26 Large ReID (official reid.onnx)", "classify",
         0},
        {"reid-yolo26x", "YOLO26 XLarge ReID (official reid.onnx)", "classify",
         0},
        // Open-vocabulary detection (CLIP text embeddings).
        {"yolov8s-world", "YOLOv8 Small (World)", "detect", 1},
        {"yolov8m-world", "YOLOv8 Medium (World)", "detect", 1},
        {"yolov8l-world", "YOLOv8 Large (World)", "detect", 1},
        {"yolov8x-world", "YOLOv8 XLarge (World)", "detect", 1},
        // Open-vocabulary instance segmentation (MobileCLIP text tower).
        {"yoloe-26n-seg", "YOLOE26 Nano (Seg)", "segment", 1},
        {"yoloe-26s-seg", "YOLOE26 Small (Seg)", "segment", 1},
        {"yoloe-26m-seg", "YOLOE26 Medium (Seg)", "segment", 1},
        {"yoloe-26l-seg", "YOLOE26 Large (Seg)", "segment", 1},
        {"yoloe-26x-seg", "YOLOE26 XLarge (Seg)", "segment", 1},
        // Prompt-free YOLOE variants (image-derived vocabulary).
        {"yoloe-26n-seg-pf", "YOLOE26 Nano (Seg, Prompt-Free)", "segment", 1},
        {"yoloe-26s-seg-pf", "YOLOE26 Small (Seg, Prompt-Free)", "segment", 1},
        {"yoloe-26m-seg-pf", "YOLOE26 Medium (Seg, Prompt-Free)", "segment", 1},
        {"yoloe-26l-seg-pf", "YOLOE26 Large (Seg, Prompt-Free)", "segment", 1},
        {"yoloe-26x-seg-pf", "YOLOE26 XLarge (Seg, Prompt-Free)", "segment", 1},
        // Text-encoder towers (also usable standalone).
        {"clip-ViT-B-32", "CLIP ViT-B/32 (Text)", "text", 1},
        {"mobileclip2_b", "MobileCLIP2-B (Text)", "text", 1},
        // Multilingual bridge (sentence-transformers clip-ViT-B-32-
        // multilingual-v1: DistilBERT tower projected into the OpenAI CLIP
        // ViT-B/32 text space) — lets the YOLO-World head consume prompts in
        // 100+ languages with zero detector changes. F16 only (released).
        {"mclip-labse-vitb32", "Multilingual CLIP Bridge (Text)", "text", 1},
};

static constexpr int kVariantCount = sizeof(kVariants) / sizeof(kVariants[0]);

// 3 quantization suffixes.
static constexpr const char* kQuantSuffixes[] = {"f32", "f16", "q8_0"};

static constexpr int kQuantCount =
        sizeof(kQuantSuffixes) / sizeof(kQuantSuffixes[0]);

// Descriptive quant notes.
static constexpr const char* kQuantNotes[] = {
        "F32 \xe2\x80\x94 full precision reference",
        "F16 \xe2\x80\x94 half precision (recommended)",
        "Q8_0 \xe2\x80\x94 8-bit quant, best accuracy/size trade",
};

struct ModelRow {
    const char* filename;
    const char* download_url;
    const char* display_name;
    const char* quant_note;
    const char* license_note;
    const char* task;
    int depth_capable;
    int end2end;
    int text_input;
    int64_t expected_bytes; /* 0 = no official baseline */
    const char* sha256;     /* NULL = no official baseline */
};

// Official release digests (exact byte count + SHA-256) for the 33 original
// detect/depth assets, from the yolo_gguf_models release audit
// (2026-08-19, ultralytics-ggml-integration-plan.md 3.2), and for the 30
// obb/sem 1024 resolution rebuilds (release audit 2026-09-18; hashes from
// the upstream cpp_ggml/models/gguf/SHA256SUMS). Later additions
// (segment/world/yoloe/pose/obb/sem 640/cls/depth s..x/text) have no published
// baseline yet — omitted, verify_model skips size/hash for them (still
// checks magic + task). Order matches kQuantSuffixes.
struct VariantDigest {
    const char* variant;
    int64_t bytes[3];  // f32, f16, q8_0
    const char* sha256[3];
};

static constexpr VariantDigest kDigests[] = {
        {"yolov8n",
         {12634464, 6342112, 3586144},
         {"b313ee45aaccec6543ebbaba9a87947a5d1e31a703982fa433adf28508447a84",
          "cef427cf9f87c6f4aa7c0a1758d7bf9386476bb4a8db6bddcbe0ac375a877b07",
          "53d9d3a8d078ead04ebd48fb473a8dc6f7a104cfff8387fd0c0d7d940839a4fa"}},
        {"yolov8s",
         {44656928, 22364736, 11915104},
         {"f4c38e042844f6ac1b572aa14cf3964c7ce47f8dda689a08f6f07997b8726e5b",
          "e41d5a5a5fcf4f7b9349cddd9d3d3af2753587ce2e4da626b2ad1ee4a576a69d",
          "21e9eeaf334de22abd1fef6a0aa8833ff9233592b9a836869d42ccd6c47fe757"}},
        {"yolov8m",
         {103583552, 51845376, 27709728},
         {"1466d8a4dc74dfcb6c54910eb1d7ec951c0081fffc9db6812ed5fc3a4fb2a2ab",
          "2f0d38e759deffd3f00018c4c1cf251e5003f6191d029b6889d375ac52019d9b",
          "70a5ee76ed7a46fb685dec6321cb764ac322e2440430e721fbf89cde9bda35f9"}},
        {"yolov8l",
         {174720864, 87431616, 46514784},
         {"25ec233d6ffd3f9ab04961cd3f2feda1e4a20d104a96a69558089a5762ad67e9",
          "e279885793c693933879ebf2e112b842d0f61b75c9b655dd28091199e9bf8325",
          "c77559bf9936c2825b8a32c41d55a16ec1704969d217f0456de4cf6313b89507"}},
        {"yolov8x",
         {272850144, 136507872, 73266464},
         {"9b9b880a7877aaeed73ad212f67555520580c440971238a93ba69ef9db7aea0a",
          "9d342a19cc00cdcbfa3a2e3454377f8faaa2493f84f31e9735ddfaee67b25d11",
          "ce168f3a0309a6c277b08e36aee4e92086699f8765b701f6bae3377dc9a485b8"}},
        {"yolo26n",
         {9682368, 4882048, 2704096},
         {"7f0b0aae5dd19b8fa5d2508db047d276ec0ce2649d4f22900f33165703d31b76",
          "303b1880135792e336be7598505d093915a3640f1b3ddffe057b532a2a7df400",
          "09768588eeaba5fd9f33a65ec675668a6410d2d636255091b0c2ed2a4b1b982b"}},
        {"yolo26s",
         {38031200, 19072928, 10205088},
         {"cb5fbf8f25100a8382a89ab9d8bfa99d126f2c591be49a872fcbba7ea511dca0",
          "051e3ba31b9ed510e44e899bde399d80143cb9df5e9c27acd06ac47acfa0fdac",
          "c191bc5a9dbfb948f4c0d4f93b53ff0254b9d447b2d693332bd6b0d069fe0689"}},
        {"yolo26m",
         {81695456, 40921952, 21831008},
         {"a54156c004a84381d6ac6baca9ffb5956e5ae884ef442bf3a694e9bf09e59dcf",
          "8653003dbc6ed933c5e19bafb5bba111d8812446daa976408431aada0a8e7023",
          "4fdd32e1b1b9ff4034546377d8ea272b698d2832b25804a54b34ea59f13ec0b7"}},
        {"yolo26l",
         {99303232, 49751488, 26547040},
         {"c94feb22c75b123ff1ca722a20a857274402fe796a21dda0e4574a294dd8acf3",
          "ed5a89f54d1795bf438033aaf3b2ae28890a9ed07e53ad1a9b4f06a0f687c6c8",
          "2e61102f589c76a97e331c75c4537c41ea0ff346130e355c4445ec20281c8aaf"}},
        {"yolo26x",
         {222977344, 111619840, 59612256},
         {"d3147c55065a447609af4854a068143f9c51d03fd019c37c3436d13d06fd102e",
          "527e17a761b4a996f55a889faac06e946db6fd857e70363ee164b5431fcf3ec6",
          "7d5a6e94e642034c63e7907914a0ebae5a6e615d595ad057528d086303671e02"}},
        {"yolo26n-depth",
         {20703040, 10390368, 5641440},
         {"13830a5e4d95e68fd165a5c298c82daadb5be47a686de56b82a5bd121e9b3ef7",
          "6ca6d946e774b28ce8a94e44d4eb20368fca61572a2934429c675cfb0868f795",
          "0d5795cd182c8c79c4c1a6f92e549f8e39841733f067d6b20764da568dfbac2f"}},
        // obb/sem 1024 checkpoint-native resolution rebuilds (bytes from
        // the yolo_gguf_models release assets, hashes from the upstream
        // SHA256SUMS). Order f32, f16, q8_0.
        {"yolo26n-obb-1024",
         {9846880, 4965280, 2719232},
         {"a5ae3bcb7739355a33376b17289487e7c21ce3f029bae3bf964a1eb438283045",
          "ef59db803f10e563d39d372af9a707efcd7f5aaa362a1ac952632143cf533ed8",
          "aab9dd0c2a1ba79e9ff41ece44f8a9c797c2f719ef0bde62e7b1bd613c78390f"}},
        {"yolo26s-obb-1024",
         {39077440, 19597504, 10485120},
         {"aaf3914ddf3851226af05de6a13026e65a1d55a8b72a78e787322b87a6f8e670",
          "972fc7e869b7eecafdd038dab342e3fa2397af898abce6e526886ea71dc1c64f",
          "c8a82b57718d1fcb512a6ea0c04db941efb64e49a52241e288546f268173310f"}},
        {"yolo26m-obb-1024",
         {84891712, 42521920, 22682688},
         {"a433db64fd0d457a3c5aca0d0c2362d62d9fa2489c79eb37442bec3e16188404",
          "499b6a6d0edf732d350a23a5e45057f393054ce8c1ad1251dec6cdb3fcf4a3af",
          "8f3cedfc8898e17527fc67ea14ca4d781494ebfc8a0f881021f7d04a8cedc124"}},
        {"yolo26l-obb-1024",
         {102499488, 51351456, 27398752},
         {"3e73649a11e94a477542c48941abc6239c061e77037e16bcf90a7b87c91d3f37",
          "bd7eedb4c4585d2aa4ef602974a9b5d89e80febfc4575a93f100c4d94ab2dcb8",
          "2c08ad4436acc74f0a438e038e6e4936ffe27595023558f6ff8987ec6cc871b6"}},
        {"yolo26x-obb-1024",
         {230314272, 115290528, 61564416},
         {"9748beda87e0d5a8193372714f9ca466bd7072dc845a9231f96c1717f5e559a7",
          "970d903e2c8ec9c362d71686dd9ad27c71cc758970ed36297418cde8420d219c",
          "df1f9a960288bc56f78137e7f165f7e955907744faa32647bea7c726598b9dcd"}},
        {"yolo26n-sem-1024",
         {6239264, 3143744, 1715744},
         {"cb50a5185afce5928305c75c74e5fe597a78f7eee3ae132f20ab2481a28c6506",
          "37a635b5296c6f6de7d44a16fab3c2a579c27e9288f32b4de39c6f538b67de28",
          "145accdaebfae48f437b2c211ee09106ef4f1445f749df5a25851822837a31d2"}},
        {"yolo26s-sem-1024",
         {24810048, 12439168, 6646688},
         {"bb07fcd7bd34765a1ba993e970cb2edc7c8e530de3f8033eb344c6007695406d",
          "a454df76e453899dff4cd02a5094a385662accb11bb1d4249bf5251d9ba5d96a",
          "42d4dee7beb08572350f39a8cbfc61eedd72d03bdb52425d162f7cb0287f401a"}},
        {"yolo26m-sem-1024",
         {52505280, 26297664, 14015552},
         {"d90fafd1f1d4269ba421d63009966542f99dcab2728387b62c16476beaaa8a6f",
          "1b8e7474d14d19a6c79625063d2297eee49cac04cf5a5778e943f470d027db80",
          "b4a98f3b7f5da7405bd0e6a064d8f58b4eee69a3a989c1359d136b4214c286a5"}},
        {"yolo26l-sem-1024",
         {66698048, 33416128, 17819360},
         {"c7c0163536fb2d7cd2e7f25ce30893d25656ae9f9d7f88a668cff775f757d6f8",
          "547ecd08c4fa487ae785e9eaca3133b49b814fd6a25ac64cc058786912fc4a9b",
          "fbc89d1eb619114461a69bb9d0b1b26814d2db1009ca1b168a4fa8b43d82d2be"}},
        {"yolo26x-sem-1024",
         {149910336, 75042816, 40111424},
         {"280343eee856ea99c4c74fb9680c6782138ddf2ed2468b60ce286785a8db32fe",
          "70668741e3ca5fe05cc710af8ba9877bf8be110fefc439edd4925a11d60d1061",
          "61edbf355f3560e917037d0282535d617e19be0c7e8c3d41f5fd95559cf5789b"}},
        // reid-yolo26*-cls family: release + Hugging Face publication audit
        // (2026-09-19; digests measured from the published bytes).
        // reid-yolo26{n,s,m,l,x}: native encoders converted from the official
        // yolo26*-reid.onnx assets (2026-09-19; digests measured from the
        // published bytes).
        {"reid-yolo26n",
         {9741408, 4894976, 3253248},
         {"6e6630faf6e9b24cffa2a52985c77320d65918b8f328f16e2b6b0a07e186d828",
          "b8882416c8e1b14e10a22ac02d49af485c52f0ea940415c8151dabca7b4b8277",
          "c721be113ab6c770df5d2b9b5366e0c0c924cf027a8bb16cc8779bd4f38daa42"}},
        {"reid-yolo26s",
         {28333184, 14201280, 8200128},
         {"013c200e1f21f2479a31559d73b659e550d0e3a75559378bf8b9807c0e249419",
          "c9de79f801d3dc445e191bc64c994ccfd3480f738b036e9c7b0c684bcf530609",
          "fa41d98979a79e91781ea0871dfd6aca893fae65c1884b8decc19e479fab9f34"}},
        {"reid-yolo26m",
         {47967392, 24025888, 13422784},
         {"ddcf31eca0f1eef8d618a17a39310c00f5b6d1ef65a77f7d709cb3729777c601",
          "c16b179a411d0e833e7e0fcffa306d64bd8ef9a6864cae19cfb47be215dde3a8",
          "2d389d76479c9a90c7e5073da2d58609c30dcdeb6eba6c46ce5451bdb096beeb"}},
        {"reid-yolo26l",
         {59740928, 29932928, 16583648},
         {"00a64abdab9e6198fb500639f89cf5ea50e1c06a425e717df4d3aae6b93abc7d",
          "737944f648ed84988b5a093670fdd13f6e6fbf49e0a53f10b1b0c9a48b67d7fe",
          "6c6725a7029da9ab0418431ff0e0b6d22f8d5c2d94f50727fabd788e80410aeb"}},
        {"reid-yolo26x",
         {129024256, 64594112, 35176480},
         {"76ed20e776047a34ac92f14757e36e4be461e3522dc6e9c29f0672e2138fad6a",
          "bf7ab447f479d95cbcbfa91efc884db28b60753505e0223744f1055d469fd466",
          "8d42d32f371e91d4ba6f7c3f190b9032e76ba690488e274287f58877088c7377"}},
};

static_assert(sizeof(kDigests) / sizeof(kDigests[0]) == 26,
              "digest count mismatch");

static const VariantDigest* findDigest(const char* variant) {
    for (const auto& d : kDigests) {
        if (std::strcmp(d.variant, variant) == 0) return &d;
    }
    return nullptr;
}

// Build the flat model list at init time.
static std::vector<ModelRow> buildModels() {
    std::vector<ModelRow> rows;
    rows.reserve(kVariantCount * kQuantCount);
    for (int vi = 0; vi < kVariantCount; ++vi) {
        const VariantInfo& info = kVariants[vi];
        // The multilingual bridge is published in F16 + Q8_0 (Q8_0 first:
        // it is the default — half the download at matching accuracy).
        const bool mclip_bridge =
                std::strcmp(info.name, "mclip-labse-vitb32") == 0;
        const char* license = mclip_bridge ? "MIT / Apache-2.0 (M-CLIP / LaBSE)"
                                           : "AGPL-3.0 (Ultralytics)";
        for (int qi = 0; qi < kQuantCount; ++qi) {
            // 0 = f32 (not published), 1 = f16, 2 = q8_0 (default).
            const int eqi =
                    mclip_bridge ? (qi == 0 ? 2 : (qi == 1 ? 1 : -1)) : qi;
            if (eqi < 0) continue;
            const int qi_eff = eqi;
            std::string filename = std::string(info.name) + "-" +
                                   kQuantSuffixes[qi_eff] + ".gguf";
            std::string url = std::string(kDownloadBase) + filename;
            std::string display = std::string(info.display) + " \xe2\x80\x94 " +
                                  kQuantNotes[qi_eff];
            rows.push_back({aicore::capi::dup_cstr(filename.c_str()),
                            aicore::capi::dup_cstr(url.c_str()),
                            aicore::capi::dup_cstr(display.c_str()),
                            aicore::capi::dup_cstr(kQuantNotes[qi_eff]),
                            license, info.task,
                            std::strcmp(info.task, "depth") == 0 ? 1 : 0,
                            std::strncmp(info.name, "yolo26", 6) == 0 &&
                                            std::strcmp(info.task, "text") != 0
                                    ? 1
                                    : 0,
                            info.text_input, 0, nullptr});
            if (const VariantDigest* d = findDigest(info.name)) {
                rows.back().expected_bytes = d->bytes[qi_eff];
                rows.back().sha256 = d->sha256[qi_eff];
            }
        }
    }
    // Deterministic source conversion recipes; publication remains separate.
    // All tasks reuse the existing metadata-driven YOLO graph.
    rows.insert(
            rows.end(),
            {
                    {"yoloe-11s-seg-source-f32.gguf", "",
                     "YOLOE 11s (Seg) - source F32",
                     "F32 - local source conversion; publication pending",
                     "AGPL-3.0 (original YOLOE / Ultralytics)", "segment", 0, 0,
                     1, 55043136,
                     "49cbecc35ff3bf1040b147013f9f69fd11fbd80c8170114fa602eb2aa"
                     "a17d1f4"},
                    {"yoloe-11s-seg-pf-source-f32.gguf", "",
                     "YOLOE 11s (Seg, Prompt-Free) - source F32",
                     "F32 - local source conversion; publication pending",
                     "AGPL-3.0 (original YOLOE / Ultralytics)", "segment", 0, 0,
                     1, 47628352,
                     "d44bb934b01144544c64afede344b60a12e434606c77239c22f59b7d0"
                     "8afedae"},
                    {"yoloe-v8l-seg-source-f32.gguf", "",
                     "YOLOE v8l (Seg) - source F32",
                     "F32 - local source conversion; publication pending",
                     "AGPL-3.0 (original YOLOE / Ultralytics)", "segment", 0, 0,
                     1, 214178496,
                     "7731722f2e27f5f7c6a1885fdc393cbe8bb7c48afc61c229f93b6bd65"
                     "dcca74d"},
                    {"yoloe-v8l-seg-pf-source-f32.gguf", "",
                     "YOLOE v8l (Seg, Prompt-Free) - source F32",
                     "F32 - local source conversion; publication pending",
                     "AGPL-3.0 (original YOLOE / Ultralytics)", "segment", 0, 0,
                     1, 191911104,
                     "89a217f39029ff9327a4b8d7c90646bc40cb0df2638c867bd5b89efb7"
                     "cea75ed"},
                    {"mobileclip-blt-source-f32.gguf", "",
                     "MobileCLIP-BLT (Text, original YOLOE) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "Apple ML MobileCLIP license; original weights apply",
                     "text", 0, 0, 1, 255413760,
                     "9240b2e54f8681ece782091ad9cb10853d018e86309d63b734b8c5524"
                     "0"
                     "d0c97b"},
                    {"yolov5m-obb-csl-dotav15-source-f32.gguf", "",
                     "YOLOv5m CSL DOTA 1.5 (X-AnyLabeling source) - F32",
                     "F32 - local conversion; publication pending",
                     "Original YOLOv5 OBB checkpoint; upstream license applies",
                     "obb", 0, 0, 0, 86599680,
                     "629758d5cb5562c9edc6daa2bfb4db2472f231a5da9d04c9143eaee54"
                     "f158e15"},
                    {"yolov5m-obb-csl-dotav20-source-f32.gguf", "",
                     "YOLOv5m CSL DOTA 2.0 (X-AnyLabeling source) - F32",
                     "F32 - local conversion; publication pending",
                     "Original YOLOv5 OBB checkpoint; upstream license applies",
                     "obb", 0, 0, 0, 86632064,
                     "c15272e175b61d4b3a3530d4cbf1b65b19b4f8c29fee8f285d055ea1"
                     "c86289c8"},
                    {"yolov5n-obb-drone-vehicle-source-f32.gguf", "",
                     "YOLOv5n CSL DroneVehicle (X-AnyLabeling source) - F32",
                     "F32 - local conversion; publication pending",
                     "Original YOLOv5 OBB checkpoint; upstream license applies",
                     "obb", 0, 0, 0, 8048160,
                     "5bcd0df71db4431ccd73e6909a3ee293e24cc4e55e063402daffa211"
                     "e85cefb3"},
                    {"yolov5s-obb-csl-dotav10-source-f32.gguf", "",
                     "YOLOv5s CSL DOTA 1.0 (X-AnyLabeling source) - F32",
                     "F32 - local conversion; publication pending",
                     "Original YOLOv5 OBB checkpoint; upstream license applies",
                     "obb", 0, 0, 0, 30170848,
                     "75dcfaa708fd1fc98d3de419c53645ee3d09ae5f6532656ac6d97a458"
                     "6fa225f"},
                    {"yolov8l-worldv2-cc3m-source-f32.gguf", "",
                     "YOLOv8l World v2 CC3M (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 186212576,
                     "22d3dc139ec6bbb35c7a89709122d6c3976799a80ed9e5bc10a75b14f"
                     "a8a5473"},
                    {"hyper-yolos-source-f32.gguf", "",
                     "hyper-yolos (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Hyper-YOLO)", "detect", 0, 0, 0, 59429504,
                     "1eff298cca34f5828563ec1d9774972ff877371cece93b16931d1601f"
                     "e92376a"},
                    {"hyper-yolos-seg-source-f32.gguf", "",
                     "hyper-yolos-seg (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Hyper-YOLO)", "segment", 0, 0, 0, 62050848,
                     "9f1e3ce28642610efce409ea952d981c74988b3f13ce819f1038ed8fb"
                     "13eed17"},
                    {"yolo11s-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-source-f32.gguf",
                     "YOLO11s (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 37815968,
                     "d6db29f5fb2d327cc2a0553b65c25be1b0e20a82e411f544f675a"
                     "f878484d7b8"},
                    {"yolo11s-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-source-f16.gguf",
                     "YOLO11s (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 18959296,
                     "c09d0240c0823d4a99ff0df9fb32b5068c9b7ac7fd2ce8740245b"
                     "a931609f19a"},
                    {"yolo11s-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-source-q8_0.gguf",
                     "YOLO11s (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 10137088,
                     "e9ddebd4916e72f8c21db99c107a600802e098ab058d8501d7f86"
                     "d843d4dd7ac"},
                    {"yolo11s-seg-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-seg-source-f32.gguf",
                     "YOLO11s Seg (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "segment", 0, 0, 0, 40437056,
                     "93f9a0732b43b3bec8768b8f03a8a2c0bd49f125a033ac8c8b7293"
                     "b3e035ec26"},
                    {"yolo11s-seg-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-seg-source-f16.gguf",
                     "YOLO11s Seg (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "segment", 0, 0, 0, 20273760,
                     "78b694bd8b91f70b2d521dc96d7b8e185ea4e61a60f83de3b0076a"
                     "38c0e52ac7"},
                    {"yolo11s-seg-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-seg-source-q8_0.gguf",
                     "YOLO11s Seg (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "segment", 0, 0, 0, 10900320,
                     "0152aaf5315f41965efe4da107d3bd2fc37169e86c1db157373c10bc"
                     "176d26ab"},
                    {"yolo11s-pose-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-pose-source-f32.gguf",
                     "YOLO11s Pose (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "pose", 0, 0, 0, 39655680,
                     "7d111aae7edcd366208153fa153d90a8092c4b2fda6114680de4f0"
                     "2edeb0584a"},
                    {"yolo11s-pose-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-pose-source-f16.gguf",
                     "YOLO11s Pose (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "pose", 0, 0, 0, 19881056,
                     "701f7d6a8eab89fa2ba6d9013ba6b46195fce1ac39526b06d0f58a"
                     "0ec9d9f80d"},
                    {"yolo11s-pose-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-pose-source-q8_0.gguf",
                     "YOLO11s Pose (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "pose", 0, 0, 0, 10701760,
                     "c3aab2b87e2a5a5e988a2298c02fa6c8f32b46c4067784721a1eea"
                     "22a540d7d2"},
                    {"yolo11s-obb-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-obb-source-f32.gguf",
                     "YOLO11s OBB (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "obb", 0, 0, 0, 38862144,
                     "c9558f687b12b3b6a1fb4ecea5825a5f5bf10eed4ff33dfc65d25d"
                     "53a17feb98"},
                    {"yolo11s-obb-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-obb-source-f16.gguf",
                     "YOLO11s OBB (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "obb", 0, 0, 0, 19483808,
                     "f699a27c53382bcdd754db3d47495b8ba8133df038fae41b895463"
                     "ea7e8800cf"},
                    {"yolo11s-obb-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-obb-source-q8_0.gguf",
                     "YOLO11s OBB (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "obb", 0, 0, 0, 10417056,
                     "fa7a21024093305e42fd71164bc2fed58da1463682e06bc2850e8a"
                     "8c2434669a"},
                    {"yolov8n-car-bus-obb-source-f32.gguf", "",
                     "YOLOv8n Car/Bus OBB (X-AnyLabeling source) - F32",
                     "F32 - local conversion; publication pending",
                     "AGPL-3.0 (Ultralytics)", "obb", 0, 0, 0, 12343936,
                     "ebef9802ed2b3dd2ab7cc7788584d2219f7f41b2b77962db709f9da74"
                     "af20ab2"},
                    {"yolo11s-car-bus-obb-source-f32.gguf", "",
                     "YOLO11s Car/Bus OBB (X-AnyLabeling source) - F32",
                     "F32 - local conversion; publication pending",
                     "AGPL-3.0 (Ultralytics)", "obb", 0, 0, 0, 38841824,
                     "9b7f9f59eaa5d79b912c09355c1ca70f62f03744e88e803d1b303bcd"
                     "23f75eb2"},
                    {"resnet50-cls-source-f32.gguf", "",
                     "ResNet50 (X-AnyLabeling source) - F32",
                     "F32 - local conversion; publication pending",
                     "Original ResNet50 checkpoint; upstream license applies",
                     "classify", 0, 0, 0, 102163424,
                     "026f02db0dff4d5d1643edd1c0582ff8ad032367b3db6a1a07f655533"
                     "308c90f"},
                    {"resnet50-cls-source-f16.gguf", "",
                     "ResNet50 (X-AnyLabeling source) - F16",
                     "F16 - local conversion; publication pending",
                     "Original ResNet50 checkpoint; upstream license applies",
                     "classify", 0, 0, 0, 51157600,
                     "07843cf54f1e3f64a6f945a093626759272e80525e041d1489d4f719d"
                     "26c8268"},
                    {"yolov5s-cls-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "832d14445627a223324666ff8431b97428ff2e8f/"
                     "yolo_models/yolov5s-cls-source-f32.gguf",
                     "YOLOv5s Classification (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "classify", 0, 0, 0, 21823040,
                     "ec7a89385b4a3a60fe35a1188f5c80a2ce3d6145b35701a6cd39b7"
                     "9642deacea"},
                    {"yolov5s-cls-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "832d14445627a223324666ff8431b97428ff2e8f/"
                     "yolo_models/yolov5s-cls-source-f16.gguf",
                     "YOLOv5s Classification (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "classify", 0, 0, 0, 10941248,
                     "b3e418d0fff38be81f79ac1c1ace36b9d9b18b8e381a909d63ec28"
                     "8e9763cef6"},
                    {"yolo11s-cls-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-cls-source-f32.gguf",
                     "YOLO11s Classification (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "classify", 0, 0, 0, 26896480,
                     "9b8c0b964962a78e0db2d57a711bfdad174a7712765f63ebdb5902"
                     "ecbc840d02"},
                    {"yolo11s-cls-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-cls-source-f16.gguf",
                     "YOLO11s Classification (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "classify", 0, 0, 0, 13485984,
                     "27b8159cb314c1e707e760bef20cc91daca06173a5a2ea40e19ce4"
                     "de67ba557f"},
                    {"yolo11s-cls-source-attention-f16-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo11s-cls-source-attention-f16-q8_0.gguf",
                     "YOLO11s Classification (X-AnyLabeling source) - Q8_0",
                     "Q8_0 with F16 attention stage - local source conversion; "
                     "acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "classify", 0, 0, 0, 9942656,
                     "9290d427f30da943e5e25a649cf89dfadcae94e714ec1d4e543548"
                     "16a3c7f2c0"},
                    {"yolov8s-cls-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-cls-source-f32.gguf",
                     "YOLOv8s Classification (X-AnyLabeling source) - "
                     "F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "classify", 0, 0, 0, 25455744,
                     "370fb0ac56e59501ba65e72ec6aba80135982baf35201cb857"
                     "ed54"
                     "2908df522f"},
                    {"yolov8s-cls-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-cls-source-f16.gguf",
                     "YOLOv8s Classification (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "classify", 0, 0, 0, 12756416,
                     "68d1ebb54eb75be8d010a6352886bad32e6ffa1e89c873d56a6b4c"
                     "90325743e0"},
                    {"yolov8s-cls-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-cls-source-q8_0.gguf",
                     "YOLOv8s Classification (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "classify", 0, 0, 0, 8004032,
                     "8e4409764307e85b5d2dbc1554c277aa1290b4313b0871bc4e40d1"
                     "a393e12ac4"},
                    {"yolov8n-pose-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8n-pose-source-f32.gguf",
                     "YOLOv8n Pose (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "pose", 0, 0, 0, 13193696,
                     "2c75547eb788a42907fd166ddc0c4e27b8e8b7132acb22465fa4ee"
                     "9f4facf37f"},
                    {"yolov8n-pose-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8n-pose-source-f16.gguf",
                     "YOLOv8n Pose (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "pose", 0, 0, 0, 6625440,
                     "e4240dbbeaf8d43d52d5c074d143a65b34e1872acce5e9c245bf16"
                     "8caa58e83d"},
                    {"yolov8n-pose-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8n-pose-source-q8_0.gguf",
                     "YOLOv8n Pose (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "pose", 0, 0, 0, 3629408,
                     "1cc7bc3f07497a346be576ad587e9b077ac7ffd8d91df3a7b8abe2"
                     "8afc043629"},
                    {"yolov8s-obb-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-obb-source-f32.gguf",
                     "YOLOv8s OBB (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "obb", 0, 0, 0, 45703200,
                     "e63f38c939a59bd91957a4cb4e3171f635df20cfe5bb215efec20f"
                     "e339ed8948"},
                    {"yolov8s-obb-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-obb-source-f16.gguf",
                     "YOLOv8s OBB (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "obb", 0, 0, 0, 22889344,
                     "c9695a2192b5a134cb4f5df37deeba5b34e2fd5102785ac2a5273f"
                     "e899edb09b"},
                    {"yolov8s-obb-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-obb-source-q8_0.gguf",
                     "YOLOv8s OBB (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "obb", 0, 0, 0, 12195168,
                     "12a688af59e1029f17e37cfdccd186478e182d4e4e9dfd1bf6a5a1"
                     "06000b7aa5"},
                    {"yolov8s-worldv2-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-worldv2-source-f32.gguf",
                     "YOLOv8s World v2 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 51195488,
                     "d70f7eabec98f56e2452d4b6db4fcc57a5302d91d997914565df84"
                     "5c070e251a"},
                    {"yolov8s-worldv2-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-worldv2-source-f16.gguf",
                     "YOLOv8s World v2 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 25728896,
                     "c86d19305ce09373394f2b5c03cc650d4fd7797e6819c37ec2ca50"
                     "6073b70578"},
                    {"yolov8s-worldv2-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-worldv2-source-q8_0.gguf",
                     "YOLOv8s World v2 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 14067680,
                     "4e08de9d0e98165a4aa47b3da07627f0ee800dea68cb97a1286c5a"
                     "c8ce3c5f28"},
                    {"yolov8m-worldv2-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8m-worldv2-source-f32.gguf",
                     "YOLOv8m World v2 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 113642144,
                     "2392dc4553b936b1047f2e4dd3982d922ca2848e462380afed5684"
                     "a3a0d2c2b6"},
                    {"yolov8m-worldv2-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8m-worldv2-source-f16.gguf",
                     "YOLOv8m World v2 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 56970336,
                     "dd85edbec82ab0f529a62d4b762a39e7ebd76a93fe45bb00e75c8c"
                     "b90010abf7"},
                    {"yolov8m-worldv2-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8m-worldv2-source-q8_0.gguf",
                     "YOLOv8m World v2 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 30890656,
                     "6b8fc4a9f008ed0a6fe9e1deab9f4dfa47a5beac593e0991846e67"
                     "6829c91b69"},
                    {"yolov8l-worldv2-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8l-worldv2-source-f32.gguf",
                     "YOLOv8l World v2 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 187446944,
                     "644b365a733619e09186bbd29b06a48b22f2a61153d4b415f2d76a"
                     "035dc060d5"},
                    {"yolov8l-worldv2-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8l-worldv2-source-f16.gguf",
                     "YOLOv8l World v2 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 93890816,
                     "f98f9fefbb600f9cf9901e69fd8ed2d18e16a1a047208747709b03"
                     "df3a45de9d"},
                    {"yolov8l-worldv2-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8l-worldv2-source-q8_0.gguf",
                     "YOLOv8l World v2 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 50466400,
                     "7a16f7b1608612fe6d29c871c09a1f7f0df9fb76c307fe1d1c1db9"
                     "886e93dd61"},
                    {"yolov8x-worldv2-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x-worldv2-source-f32.gguf",
                     "YOLOv8x World v2 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 291640192,
                     "7196f70832a408f3b7bde80d23439e4f1a4c807791944465374b65"
                     "9590116c38"},
                    {"yolov8x-worldv2-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x-worldv2-source-f16.gguf",
                     "YOLOv8x World v2 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 146000000,
                     "81a32f8b20fb49f0bb42e9bd8229e71c078d0db2ce1c3a5bad6b84"
                     "b14a8bc982"},
                    {"yolov8x-worldv2-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x-worldv2-source-q8_0.gguf",
                     "YOLOv8x World v2 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 1, 78937728,
                     "eccfa3ce26bda0c314fda01bd1af7501a726940fd8eb98489d32a2"
                     "522eb9c10b"},
                    {"yolov8n-oiv7-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8n-oiv7-source-f32.gguf",
                     "YOLOv8n-oiv7 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 14009856,
                     "2e82453673103d6b0875a35daf9d6f4b46576917ca6f5288e8e487"
                     "3e1b876eb7"},
                    {"yolov8n-oiv7-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8n-oiv7-source-f16.gguf",
                     "YOLOv8n-oiv7 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 7039648,
                     "a1ed9a1d1144ca277e4a3a7a76685decc32ad873025f51cf31e6e1"
                     "370cf75a6c"},
                    {"yolov8n-oiv7-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8n-oiv7-source-q8_0.gguf",
                     "YOLOv8n-oiv7 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 4204192,
                     "2f173a0e5b89bcc9b40357d6cf1d74cf1638ec4fef8b36874637e1"
                     "7f5e2d01cb"},
                    {"yolov8s-oiv7-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-oiv7-source-f32.gguf",
                     "YOLOv8s-oiv7 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 45472288,
                     "1e573e2934920e01f4c9b2b1e09d6e25b89fa4e5a1362352999f28"
                     "d7fd7eeff8"},
                    {"yolov8s-oiv7-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-oiv7-source-f16.gguf",
                     "YOLOv8s-oiv7 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 22779968,
                     "c80e15cf31640924199b84731da04c03aa744f636f4ef1bb77ffd7"
                     "bc782b6d8a"},
                    {"yolov8s-oiv7-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8s-oiv7-source-q8_0.gguf",
                     "YOLOv8s-oiv7 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 12142848,
                     "920c4df3ec87432c936aa8cadd61d074b99004304cf08b682b23bc"
                     "5efdb7b1c5"},
                    {"yolov8m-oiv7-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8m-oiv7-source-f32.gguf",
                     "YOLOv8m-oiv7 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 104799040,
                     "12f64644ad66cde8133fdfc70be528e2e345f6f5923186cd8c3202"
                     "fa793eabf8"},
                    {"yolov8m-oiv7-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8m-oiv7-source-f16.gguf",
                     "YOLOv8m-oiv7 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 52460672,
                     "a71d08b9292dfec1fd94841478626c5649c0be1372ecb2de555646"
                     "21e999885c"},
                    {"yolov8m-oiv7-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8m-oiv7-source-q8_0.gguf",
                     "YOLOv8m-oiv7 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 28043744,
                     "c39aac2f94d4f6a4e4eb0df533f6b390676589a173080d261d1df1"
                     "797d6e4e14"},
                    {"yolov8l-oiv7-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8l-oiv7-source-f32.gguf",
                     "YOLOv8l-oiv7 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 176336448,
                     "db51a2409bd8beedf525327a4004916a40d0ce2254f47c0132c5fa"
                     "9fd4c6759c"},
                    {"yolov8l-oiv7-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8l-oiv7-source-f16.gguf",
                     "YOLOv8l-oiv7 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 88246944,
                     "d34d5e62e79df36696492b5ada6e1f1d20eaa6d0e0360cd7a8057d"
                     "d7ac0e9a4f"},
                    {"yolov8l-oiv7-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8l-oiv7-source-q8_0.gguf",
                     "YOLOv8l-oiv7 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 46955072,
                     "659889281fe2ebe19188fb46a8ca68c8dab4e61494b000844b0d38"
                     "e94f6863e4"},
                    {"yolov8x-oiv7-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x-oiv7-source-f32.gguf",
                     "YOLOv8x-oiv7 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 274865856,
                     "8d421fdd02e35755f7fba5c32110b09308f3374fa9760c08b458ce"
                     "df98b80f5a"},
                    {"yolov8x-oiv7-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x-oiv7-source-f16.gguf",
                     "YOLOv8x-oiv7 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 137523264,
                     "30dd6ce724044733a214b9aacb51dcc0a72a6ceb5d96b107909cde"
                     "f152e6bbaf"},
                    {"yolov8x-oiv7-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x-oiv7-source-q8_0.gguf",
                     "YOLOv8x-oiv7 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 73813024,
                     "168ddda50055228290de2d1fccd579e0c843b309dc125705968a08"
                     "a4fcf4c1f6"},
                    {"yolov8x6-oiv7-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x6-oiv7-source-f32.gguf",
                     "YOLOv8x6-oiv7 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 392276160,
                     "1378bf58badd81bb05225a848b7f90851087449b8e12e1c0b6fb42"
                     "7ac04ac3ae"},
                    {"yolov8x6-oiv7-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x6-oiv7-source-f16.gguf",
                     "YOLOv8x6-oiv7 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 196260288,
                     "9618f2fb971bb3a1a59033d2295b04e44e30beefd96d380281f2ea"
                     "8fa62d5dc9"},
                    {"yolov8x6-oiv7-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x6-oiv7-source-q8_0.gguf",
                     "YOLOv8x6-oiv7 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 0, 0, 105105248,
                     "e45047c86689fcc0d32dcba4b4c4a694ec52545002d90769a3022c"
                     "6d853c227d"},
                    {"yolov8x-pose-p6-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x-pose-p6-source-f32.gguf",
                     "YOLOv8x-pose-p6 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "pose", 0, 0, 0, 396631200,
                     "830c2f087728e0392ce4d79cdb2106c91deca32ef8127201dc5480"
                     "a6547376bd"},
                    {"yolov8x-pose-p6-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x-pose-p6-source-f16.gguf",
                     "YOLOv8x-pose-p6 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "pose", 0, 0, 0, 198432288,
                     "88a25d6890495e1c86981f9faeffbe2d0e1459581251e8bb87058f"
                     "5b6b2294ff"},
                    {"yolov8x-pose-p6-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov8x-pose-p6-source-q8_0.gguf",
                     "YOLOv8x-pose-p6 (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "pose", 0, 0, 0, 106485184,
                     "1ee8febcbb13adffcf9285a0d67fbaf92943107269afcbd41bdad4"
                     "3e5565ff87"},
                    {"yolov10n-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10n-source-f32.gguf",
                     "yolov10n (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 9235424,
                     "422aa372c10f8ad4cca4a795d0e080d4eb06ebf992815c112e60e7e3b"
                     "03162ea"},
                    {"yolov10n-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10n-source-f16.gguf",
                     "yolov10n (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 4654848,
                     "813b78b6b707da1e5b02d839a0cca99ca7c59077bd52256ffa5e8059e"
                     "ac97663"},
                    {"yolov10n-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10n-source-q8_0.gguf",
                     "yolov10n (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 2578400,
                     "956eb14327c0d9c765eaf4ba7fabe57d8d900d609697473c433e8334c"
                     "12cc156"},
                    {"yolov10s-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10s-source-f32.gguf",
                     "yolov10s (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 29035392,
                     "294bbd5ce27b9bc6d09717447efd64759c43ba5dd7bd06fb6883dcaf3"
                     "5bfeb28"},
                    {"yolov10s-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10s-source-f16.gguf",
                     "yolov10s (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 14573728,
                     "6eb9339ef8d53d9fc147f55178c0c25b590413da87cd5b627163c684d"
                     "a0f659f"},
                    {"yolov10s-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10s-source-q8_0.gguf",
                     "yolov10s (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 7871840,
                     "cb4f2082b1972b06c260487a91de421598418cb2b58073083e055d7d5"
                     "8f9f677"},
                    {"yolov10m-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10m-source-f32.gguf",
                     "yolov10m (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 61491008,
                     "8df3f73ca6a25644846575ec618a36b007c4645abec7e6a100d460538"
                     "956b34a"},
                    {"yolov10m-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10m-source-f16.gguf",
                     "yolov10m (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 30833856,
                     "13d6ed52943f4c099960f48dd5ffe4d80d7cca897cb843f3a2d6c9d31"
                     "e7624c2"},
                    {"yolov10m-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10m-source-q8_0.gguf",
                     "yolov10m (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 16660032,
                     "d828db6829b473e45a852824ace8b84ba12113a27656eb61e4899016c"
                     "22e6dfc"},
                    {"yolov10b-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10b-source-f32.gguf",
                     "yolov10b (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 76318752,
                     "2c5af5e27faf1b25d43255b3d6a31f45e3c6d6c59a0d328f50ecfd306"
                     "1a3b227"},
                    {"yolov10b-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10b-source-f16.gguf",
                     "yolov10b (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 38259840,
                     "3f14adc58472421c537d8e2ded8243c372e8e8a3b277509401119e7b4"
                     "db35ca2"},
                    {"yolov10b-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10b-source-q8_0.gguf",
                     "yolov10b (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 20521472,
                     "191b6a7ffd081835886ccde9d93850df79762588669d252de64785217"
                     "ccccd1a"},
                    {"yolov10l-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10l-source-f32.gguf",
                     "yolov10l (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 97553120,
                     "4f967b98531c52d7482503a82a4be8dbf5319609a689ff1761edebaae"
                     "fec8787"},
                    {"yolov10l-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10l-source-f16.gguf",
                     "yolov10l (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 48901952,
                     "dbeb4396e5bf023b4feec39aff7c4866d82a91888dd5ab0ed31b32630"
                     "d277a5f"},
                    {"yolov10l-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10l-source-q8_0.gguf",
                     "yolov10l (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 26232704,
                     "81050f063dc49b2f101237bd9a493c889ac2d62b95e1971db8524e844"
                     "dce9724"},
                    {"yolov10x-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10x-source-f32.gguf",
                     "yolov10x (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 117970528,
                     "23530513e535c3c178499afe62a64ff8e9d115f89686da3dd40767b90"
                     "fc07736"},
                    {"yolov10x-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10x-source-f16.gguf",
                     "yolov10x (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 59155936,
                     "a622de9874b9ae87555a672ff4bb97c65a57c745d7c7c5ff920f6550e"
                     "956431c"},
                    {"yolov10x-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov10x-source-q8_0.gguf",
                     "yolov10x (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (Ultralytics)", "detect", 0, 1, 0, 32490432,
                     "91c93410d5e07aee74e88b196916666cacce05c7c92cfc117048e0fd8"
                     "f786f3b"},
                    {"yolov9c-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov9c-source-f32.gguf",
                     "yolov9c (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 136034016,
                     "298313e1bf98614ee89a724c3e7c1e076497ef8b9b3fa502cc61c9637"
                     "92d5d68"},
                    {"yolov9c-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov9c-source-f16.gguf",
                     "yolov9c (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 68119488,
                     "15b06c61d43f3f631b7a347e283cd73f85da22748076b67bd25b0d4cb"
                     "5b23569"},
                    {"yolov9c-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov9c-source-q8_0.gguf",
                     "yolov9c (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 36284896,
                     "4efe71886fc5cc68030aef7a4520fe8974d7dc9565a64bf8745977381"
                     "70895cc"},
                    {"yolov9e-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov9e-source-f32.gguf",
                     "yolov9e (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 97862400,
                     "9132fb6e3862860f8b5784d60a986ef7b310525135988f306b1762210"
                     "c668f3a"},
                    {"yolov9e-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov9e-source-f16.gguf",
                     "yolov9e (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 49022304,
                     "feb43ebed5f423b6a12cbfce830b4f18757af0d96b861aa194ec13f6f"
                     "d349ead"},
                    {"yolov9e-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov9e-source-q8_0.gguf",
                     "yolov9e (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 26156480,
                     "f4e6ab1f90412c73d56d0f7812d69fc1f90c72b951e359fba4f51da99"
                     "5c673b7"},
                    {"gelan-c-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/gelan-c-source-f32.gguf",
                     "gelan-c (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 101977856,
                     "f70fa31d7101ab706ea411e5f81cabd225cd4a48362e10e880bbf52e8"
                     "cdf66b8"},
                    {"gelan-c-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/gelan-c-source-f16.gguf",
                     "gelan-c (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 51085664,
                     "4334bf4007fa304164b1a099bc5ea4d4394a2ec66fa868b151e58f072"
                     "91d2fc8"},
                    {"gelan-c-source-f16-feature-regression-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "832d14445627a223324666ff8431b97428ff2e8f/"
                     "yolo_models/"
                     "gelan-c-source-f16-feature-regression-q8_0.gguf",
                     "gelan-c (X-AnyLabeling source) - F16 features / Q8_0 "
                     "regression",
                     "F16 feature/classification paths, Q8_0 regression heads; "
                     "acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 50394496,
                     "95881c903b8aaaf18a27e74ec56fab77ea8a0f82b068d1f37d97a5739"
                     "afcc4ad"},
                    {"gelan-e-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/gelan-e-source-f32.gguf",
                     "gelan-e (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 232415776,
                     "bdd1fad59ddedcf06ee98293b6b121b1e2f95ad224ca28454e7ae2b85"
                     "ccadea5"},
                    {"gelan-e-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/gelan-e-source-f16.gguf",
                     "gelan-e (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 116397824,
                     "808c4d3511cec416fc37674f562d4a1395a2e56609519eb4b729a248a"
                     "f829dc6"},
                    {"gelan-e-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/gelan-e-source-q8_0.gguf",
                     "gelan-e (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv9)", "detect", 0, 0, 0, 62041664,
                     "c4321aad1c01af10e197d743e6d6d73aaa1bf764f9c760b92f58930f4"
                     "e6d56f2"},
                    {"yolo12n-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12n-source-f32.gguf",
                     "yolo12n (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 10411552,
                     "40a0f6b947c93481c6ebcb26df3f636683c137bca60c58be49ee96c4a"
                     "cc6b35d"},
                    {"yolo12n-source-backbone-f32-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12n-source-backbone-f32-f16.gguf",
                     "yolo12n (X-AnyLabeling source) - F16 (backbone F32)",
                     "F16 (backbone F32) - local source conversion; acceptance "
                     "pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 7999904,
                     "ea02ef0a6580390b5e5fbf46ef0fea6f3af67c9be7d5b1ccbb021d8be"
                     "de4a382"},
                    {"yolo12n-source-backbone-f32-last-mlp-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/"
                     "yolo12n-source-backbone-f32-last-mlp-q8_0.gguf",
                     "yolo12n (X-AnyLabeling source) - Q8_0 (last projection; "
                     "backbone F32)",
                     "Q8_0 (last projection; backbone F32) - local source "
                     "conversion; "
                     "acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 7903616,
                     "194268aa76757b61abf4f8ef2cde767f7c163f0101047cd73cff014b1"
                     "a4b2773"},
                    {"yolo12s-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12s-source-f32.gguf",
                     "yolo12s (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 37095616,
                     "1b6431d1d39418fb6c66c377971a668f98d8945fdbfdb7a77cee4cded"
                     "248cd7c"},
                    {"yolo12s-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12s-source-f16.gguf",
                     "yolo12s (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 18617312,
                     "644711904241cddbd6872c504ef8b15fd5f629050df90f5a0d005d3aa"
                     "47e7e30"},
                    {"yolo12s-source-mlp-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12s-source-mlp-q8_0.gguf",
                     "yolo12s (X-AnyLabeling source) - Q8_0 (feed-forward "
                     "matrices Q8)",
                     "Q8_0 (feed-forward matrices Q8) - local source "
                     "conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 17388256,
                     "c1f2cbfd8bc8d061d817d55e25dde4734c4a26a688cc4720da6a514cf"
                     "a17ba24"},
                    {"yolo12m-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12m-source-f32.gguf",
                     "yolo12m (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 80718880,
                     "c4034c1b49bc162c40844f28df62106a2170e195caa16cd45a91f6689"
                     "8b072e0"},
                    {"yolo12m-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12m-source-f16.gguf",
                     "yolo12m (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 40451712,
                     "f25bdb2b3713286543f647c18f28a8ffc89d22d6ef228934d9b3febc4"
                     "80ee198"},
                    {"yolo12m-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12m-source-q8_0.gguf",
                     "yolo12m (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 21687648,
                     "e2f409b702b6efc995dfac165ea057c9849faf31608b0b3988cda1d04"
                     "8af9c57"},
                    {"yolo12l-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12l-source-f32.gguf",
                     "yolo12l (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 105686720,
                     "7e1a228e7dd44b6c58a520812af2da69f7e5a396740171cb23d333b31"
                     "d8a0ff6"},
                    {"yolo12l-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12l-source-f16.gguf",
                     "yolo12l (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 52988192,
                     "b804a52582b222f8ae0a89354525b981fd11c6fce1e195657e3551277"
                     "121473d"},
                    {"yolo12l-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12l-source-q8_0.gguf",
                     "yolo12l (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 29669216,
                     "27b245b7051abe8798da374995623bc9c620f3557820b7497ea697483"
                     "b2068e8"},
                    {"yolo12x-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12x-source-f32.gguf",
                     "yolo12x (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 236626624,
                     "7493d101b36fc6ab21eb2a2d4810e750640d4996d8604a1f9bf78b38b"
                     "a3d9d82"},
                    {"yolo12x-source-backbone-head-f32-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12x-source-backbone-head-f32-f16.gguf",
                     "yolo12x (X-AnyLabeling source) - F16 (backbone and head "
                     "F32)",
                     "F16 (backbone and head F32) - local source conversion; "
                     "acceptance "
                     "pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 224977600,
                     "2fe0bfa93b3fb4fcf3950f46f6f7356a616becb466f373a46a2cb7790"
                     "d8b106a"},
                    {"yolo12x-source-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolo12x-source-q8_0.gguf",
                     "yolo12x (X-AnyLabeling source) - Q8_0",
                     "Q8_0 - local source conversion; acceptance pending",
                     "AGPL-3.0 (YOLO12)", "detect", 0, 0, 0, 66254688,
                     "0cb095c4ea12a19b6276d01c907dfb9be3e36e3180eddaaccd655dc14"
                     "4615598"},
                    {"yolov5n-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov5n-source-f32.gguf",
                     "yolov5n (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv5 v7)", "detect", 0, 0, 0, 7497088,
                     "3bba7ae7b19c945860cadf6f66560df8247509712f9f059740248e49a"
                     "46863ce"},
                    {"yolov5n-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov5n-source-f16.gguf",
                     "yolov5n (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv5 v7)", "detect", 0, 0, 0, 3773312,
                     "75f544752fce92577e5fee59fdf99068965d0be65a683bc41697d9b69"
                     "c6b0920"},
                    {"yolov5s-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov5s-source-f32.gguf",
                     "yolov5s (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv5 v7)", "detect", 0, 0, 0, 28931008,
                     "2ae1eede72f058631ece8135a25862649021f9f2497255fd1584ff7f0"
                     "c601f01"},
                    {"yolov5s-source-backbone-f32-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov5s-source-backbone-f32-f16.gguf",
                     "yolov5s (X-AnyLabeling source) - F16 (backbone F32)",
                     "F16 (backbone F32) - local source conversion; acceptance "
                     "pending",
                     "GPL-3.0 (YOLOv5 v7)", "detect", 0, 0, 0, 23083712,
                     "1ffe2eeda0f64d6049fa94f0d917d57f33e9955db52ebdd15ef505146"
                     "bc696bc"},
                    {"yolov5m-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov5m-source-f32.gguf",
                     "yolov5m (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv5 v7)", "detect", 0, 0, 0, 84725376,
                     "fc84db53f761f551d5e7d8d5388afebf7867edbada7902b6e117929f2"
                     "f7f2c46"},
                    {"yolov5m-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov5m-source-f16.gguf",
                     "yolov5m (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv5 v7)", "detect", 0, 0, 0, 42419328,
                     "d05d865c404869d8c25e86364d30cd8e6fd67e451f00bccfdd1d4dfd4"
                     "fb32a75"},
                    {"yolov5l-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov5l-source-f32.gguf",
                     "yolov5l (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv5 v7)", "detect", 0, 0, 0, 186180768,
                     "d4ddd462da4a1245055b8bf54e09da7ee5612d60b3edc084efc372314"
                     "fe17d2e"},
                    {"yolov5l-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov5l-source-f16.gguf",
                     "yolov5l (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv5 v7)", "detect", 0, 0, 0, 93174944,
                     "8bbd31c26e008fa38dd4440bfd2089cc56d3d6c66d9b10f73998891ee"
                     "d90a625"},
                    {"yolov5x-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov5x-source-f32.gguf",
                     "yolov5x (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv5 v7)", "detect", 0, 0, 0, 346875328,
                     "6ee9a21e4f7d3801b15a4817b14cfd904140b291695edc4b974e2676f"
                     "177a24b"},
                    {"yolov5x-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov5x-source-f16.gguf",
                     "yolov5x (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv5 v7)", "detect", 0, 0, 0, 173555648,
                     "d6abffee4242a87d85f6ef0ee6d485d15a1f6d089b98f4dd7b590053b"
                     "1374ef3"},
                    {"yolov6s-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov6s-source-f32.gguf",
                     "yolov6s (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv6)", "detect", 0, 0, 0, 74179296,
                     "b5365216392ea9a7c5262cd82e095be8f8f7e20f0718e7f53240d1811"
                     "681b950"},
                    {"yolov6s6-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov6s6-source-f32.gguf",
                     "yolov6s6 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv6)", "detect", 0, 0, 0, 165617088,
                     "83605e03b6178f0115e440144eb53fd873007e110134fb23caf1db568"
                     "a13e220"},
                    {"yolov6s_mbla-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov6s_mbla-source-f32.gguf",
                     "yolov6s_mbla (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv6)", "detect", 0, 0, 0, 46487808,
                     "e497bd8f632be44028e693658994e96abc86ca3404ef74dde503a7392"
                     "f303600"},
                    {"yolov6m_mbla-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov6m_mbla-source-f32.gguf",
                     "yolov6m_mbla (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv6)", "detect", 0, 0, 0, 104289472,
                     "3f83973f4cf3d5e808dc1ea0627153bdac74650c0f198aa217e5cd5f0"
                     "ce76b2a"},
                    {"yolov6l_mbla-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov6l_mbla-source-f32.gguf",
                     "yolov6l_mbla (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv6)", "detect", 0, 0, 0, 185147520,
                     "734ba15efef70125a8d2c7eaa57892c41fd3807a5fb8064697a13a349"
                     "4002d47"},
                    {"yolov6x_mbla-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/yolov6x_mbla-source-f32.gguf",
                     "yolov6x_mbla (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv6)", "detect", 0, 0, 0, 315397408,
                     "acbe97dcca57f17891a2bca9e479b19013df0318d509f6dbe35ff15d0"
                     "685ca2a"},
                    {"gold_yolo_n-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/gold_yolo_n-source-f32.gguf",
                     "gold_yolo_n (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (Gold-YOLO)", "detect", 0, 0, 0, 22520352,
                     "b285bb4db621b3347a12a2cdc6c560c597824d4373db3c617369c6d2b"
                     "07b4bf7"},
                    {"gold_yolo_s-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/gold_yolo_s-source-f32.gguf",
                     "gold_yolo_s (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (Gold-YOLO)", "detect", 0, 0, 0, 86072224,
                     "c655c5bd4bdd6d3ab0d2a22a260ac8727cb94836e06f569abbbe30631"
                     "1d4f892"},
                    {"gold_yolo_m-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/gold_yolo_m-source-f32.gguf",
                     "gold_yolo_m (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (Gold-YOLO)", "detect", 0, 0, 0, 165341088,
                     "84f771e6d3125f45be65b00fd7b08a33561c6be33b0f51537c863579c"
                     "0d91794"},
                    {"gold_yolo_l-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/gold_yolo_l-source-f32.gguf",
                     "gold_yolo_l (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (Gold-YOLO)", "detect", 0, 0, 0, 300275008,
                     "afa7c7e97d05e927f138a54e85f9fa72690648ca0c97fa0b21067d03b"
                     "cd2a362"},
                    {"doclayout_yolo-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                     "yolo_models/doclayout_yolo-source-f32.gguf",
                     "DocLayout-YOLO (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "AGPL-3.0 (DocLayout-YOLO)", "detect", 0, 1, 0, 95388608,
                     "908bac2484c6282efdd2b1a1decf948fdfc016197c3db3ae5e946fa60"
                     "128212a"},
                    {"yolov7-source-f32.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "832d14445627a223324666ff8431b97428ff2e8f/"
                     "yolo_models/yolov7-source-f32.gguf",
                     "YOLOv7 (X-AnyLabeling source) - F32",
                     "F32 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv7)", "detect", 0, 0, 0, 147662112,
                     "8f32689d9f99c1a8fcbedaca778ecfc18539b25308f3f58a1cc60d37a"
                     "5d98db7"},
                    {"yolov7-source-f16.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "832d14445627a223324666ff8431b97428ff2e8f/"
                     "yolo_models/yolov7-source-f16.gguf",
                     "YOLOv7 (X-AnyLabeling source) - F16",
                     "F16 - local source conversion; acceptance pending",
                     "GPL-3.0 (YOLOv7)", "detect", 0, 0, 0, 73899104,
                     "7924106e42099f5cc787cc2e6172736c1b4149d284bd5c6a2f8a21ded"
                     "eeccdf8"},
                    {"yolov7-source-small-path-f16-q8_0.gguf",
                     "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                     "832d14445627a223324666ff8431b97428ff2e8f/"
                     "yolo_models/yolov7-source-small-path-f16-q8_0.gguf",
                     "YOLOv7 (X-AnyLabeling source) - Q8_0 (small-object path "
                     "F16)",
                     "Q8_0 (small-object path F16) - local source conversion; "
                     "acceptance pending",
                     "GPL-3.0 (YOLOv7)", "detect", 0, 0, 0, 61243520,
                     "ab397af63c91287c45b290292236da623192960482561cc39c0662b06"
                     "7cecd79"},
                    {"yolov6lite-l-face-source-f32.gguf",
                     "https://huggingface.co/Asher-1/YOLOv6Face-GGUF/resolve/"
                     "cf23001e6d98efd3c715dbb11631086a07f10b5e/"
                     "yolov6lite-l-face-source-f32.gguf",
                     "YOLOv6Lite-L Face (X-AnyLabeling source) - F32",
                     "F32 - full precision", "GPL-3.0 (YOLOv6)", "pose", 0, 0,
                     0, 4326656,
                     "e446232f163c21bc85afb2bc0d50a4b09dcabd0bd6cf6acdb1bf1b580"
                     "20272e2"},
                    {"yolov6lite-m-face-source-f32.gguf",
                     "https://huggingface.co/Asher-1/YOLOv6Face-GGUF/resolve/"
                     "cf23001e6d98efd3c715dbb11631086a07f10b5e/"
                     "yolov6lite-m-face-source-f32.gguf",
                     "YOLOv6Lite-M Face (X-AnyLabeling source) - F32",
                     "F32 - full precision", "GPL-3.0 (YOLOv6)", "pose", 0, 0,
                     0, 3103552,
                     "e592036c48f0ce5bd825ee077ac154de79ecd32043ef9b2ebead50a34"
                     "562b692"},
                    {"yolov6lite-s-face-source-f32.gguf",
                     "https://huggingface.co/Asher-1/YOLOv6Face-GGUF/resolve/"
                     "cf23001e6d98efd3c715dbb11631086a07f10b5e/"
                     "yolov6lite-s-face-source-f32.gguf",
                     "YOLOv6Lite-S Face (X-AnyLabeling source) - F32",
                     "F32 - full precision", "GPL-3.0 (YOLOv6)", "pose", 0, 0,
                     0, 2175808,
                     "37d123541dfd6330a3d6df1361508a6c71fda9eaf9473276fd3441915"
                     "3f7ef85"},
            });
    return rows;
}

static const std::vector<ModelRow> kModels = buildModels();

static int modelCount() { return static_cast<int>(kModels.size()); }

static bool roleMatches(enum aicore_yolo_model_role role, const ModelRow& row) {
    const bool closed_set = row.text_input == 0;
    switch (role) {
        case AICORE_YOLO_ROLE_DETECTION:
            return closed_set && row.task != nullptr &&
                   std::strcmp(row.task, "detect") == 0;
        case AICORE_YOLO_ROLE_DEPTH:
            return row.task != nullptr && std::strcmp(row.task, "depth") == 0;
        case AICORE_YOLO_ROLE_SEGMENT:
            return closed_set && row.task != nullptr &&
                   std::strcmp(row.task, "segment") == 0;
        case AICORE_YOLO_ROLE_POSE:
            return row.task != nullptr && std::strcmp(row.task, "pose") == 0;
        case AICORE_YOLO_ROLE_OBB:
            return row.task != nullptr && std::strcmp(row.task, "obb") == 0;
        case AICORE_YOLO_ROLE_CLASSIFY:
            return row.task != nullptr &&
                   std::strcmp(row.task, "classify") == 0;
        case AICORE_YOLO_ROLE_SEMANTIC:
            return row.task != nullptr &&
                   std::strcmp(row.task, "semantic") == 0;
        case AICORE_YOLO_ROLE_WORLD:
            return row.task != nullptr && row.text_input != 0 &&
                   std::strcmp(row.task, "detect") == 0;
        case AICORE_YOLO_ROLE_YOLOE:
            return row.task != nullptr && row.text_input != 0 &&
                   std::strcmp(row.task, "segment") == 0;
        case AICORE_YOLO_ROLE_TEXT:
            return row.task != nullptr && std::strcmp(row.task, "text") == 0;
        case AICORE_YOLO_ROLE_ANY:
        default:
            return true;
    }
}

static aicore_yolo_model_entry toEntry(const ModelRow& row) {
    // Annotation defaults follow X-AnyLabeling's YOLO adapter/configs.
    // NMS-free heads retain an IoU value for sliced-detection merging only.
    const bool pose = std::strcmp(row.task, "pose") == 0;
    const bool world = std::strstr(row.filename, "-world") != nullptr;
    // This pinned config uses obsolete aliases ignored by the upstream adapter.
    const bool sourceWorldMedium =
            std::strstr(row.filename, "yolov8m-worldv2-source-") ==
            row.filename;
    const bool yoloe = std::strncmp(row.filename, "yoloe-", 6) == 0;
    const bool carBus =
            std::strstr(row.filename, "-car-bus-obb-source-") != nullptr;
    const bool csl = std::strncmp(row.filename, "yolov5", 6) == 0 &&
                     std::strcmp(row.task, "obb") == 0;
    const bool nms = std::strcmp(row.task, "detect") == 0 ||
                     std::strcmp(row.task, "segment") == 0 || pose ||
                     std::strcmp(row.task, "obb") == 0;
    const float confidence = carBus || (world && !sourceWorldMedium) ? 0.10f
                             : pose                                  ? 0.50f
                                                                     : 0.25f;
    const float iou = carBus                              ? 0.50f
                      : csl                               ? 0.20f
                      : world && !sourceWorldMedium       ? 0.30f
                      : yoloe || row.end2end              ? 0.70f
                      : pose                              ? 0.60f
                      : std::strcmp(row.task, "obb") == 0 ? 0.70f
                                                          : 0.45f;
    return {row.filename,
            row.download_url,
            row.display_name,
            row.quant_note,
            row.license_note,
            row.task,
            row.depth_capable,
            row.end2end,
            row.text_input,
            nms || std::strcmp(row.task, "classify") == 0 ? confidence : -1.0f,
            nms ? iou : -1.0f,
            static_cast<uint64_t>(row.expected_bytes),
            row.sha256};
}

// Immutable catalog-sized storage keeps every exported pointer stable.
static const std::vector<aicore_yolo_model_entry> g_entry_store = [] {
    std::vector<aicore_yolo_model_entry> entries;
    entries.reserve(kModels.size());
    for (const auto& row : kModels) entries.push_back(toEntry(row));
    return entries;
}();

static const aicore_yolo_model_entry* entry_at(size_t index) {
    if (index >= g_entry_store.size()) return nullptr;
    return &g_entry_store[index];
}

}  // namespace

AICORE_CAPI int aicore_yolo_model_count(enum aicore_yolo_model_role role) {
    int n = 0;
    for (const auto& row : kModels) {
        if (roleMatches(role, row)) ++n;
    }
    return n;
}

AICORE_CAPI int aicore_yolo_model_default_index(
        enum aicore_yolo_model_role role) {
    // Per-role default declaration: the first row of the role-filtered
    // view whose note carries the visible "(recommended)" marker. Reading
    // the marker here (instead of hard-coding row offsets) keeps the
    // declaration and the user-facing label from ever drifting apart. The
    // returned index is relative to the role-filtered view, matching
    // aicore_yolo_model_at(index, role).
    int view = 0;
    for (const auto& row : kModels) {
        if (!roleMatches(role, row)) continue;
        if (row.quant_note && std::strstr(row.quant_note, "(recommended)")) {
            return view;
        }
        ++view;
    }
    return 0;
}

AICORE_CAPI const aicore_yolo_model_entry* aicore_yolo_model_at(
        int index, enum aicore_yolo_model_role role) {
    if (index < 0) return nullptr;
    int seen = -1;
    for (size_t i = 0; i < kModels.size(); ++i) {
        if (!roleMatches(role, kModels[i])) continue;
        ++seen;
        if (seen == index) return entry_at(i);
    }
    return nullptr;
}

AICORE_CAPI const aicore_yolo_model_entry* aicore_yolo_model_by_filename(
        const char* filename) {
    if (filename == nullptr || filename[0] == '\0') return nullptr;
    for (size_t i = 0; i < kModels.size(); ++i) {
        if (std::strcmp(kModels[i].filename, filename) == 0) {
            return entry_at(i);
        }
    }
    return nullptr;
}

AICORE_CAPI const char* aicore_yolo_model_download_base(void) {
    return kDownloadBase;
}

static const aicore_yolo_sam2_pipeline_entry kSam2Pipelines[] = {
        {"yolov8-sam2-q8", "YOLOv8s + SAM2.1 Base+", "yolov8s-q8_0.gguf",
         "sam2.1_hiera_base_plus_q8_0.gguf", .25f, .45f},
        {"yolov8-sam2-f16", "YOLOv8s + SAM2.1 Base+", "yolov8s-f16.gguf",
         "sam2.1_hiera_base_plus_f16.gguf", .25f, .45f}};

AICORE_CAPI int aicore_yolo_sam2_pipeline_count(void) {
    return int(sizeof(kSam2Pipelines) / sizeof(kSam2Pipelines[0]));
}

AICORE_CAPI const aicore_yolo_sam2_pipeline_entry* aicore_yolo_sam2_pipeline_at(
        int index) {
    return index >= 0 && index < aicore_yolo_sam2_pipeline_count()
                   ? &kSam2Pipelines[index]
                   : nullptr;
}

AICORE_CAPI const aicore_yolo_sam2_pipeline_entry*
aicore_yolo_sam2_pipeline_by_id(const char* id) {
    if (id)
        for (const auto& entry : kSam2Pipelines)
            if (std::strcmp(id, entry.id) == 0) return &entry;
    return nullptr;
}

static const aicore_yolo_detect_classify_pipeline_entry
        kDetectClassifyPipelines[] = {
                {"yolov5s-resnet50-f32", "YOLOv5s + ResNet50",
                 "yolov5s-source-f32.gguf", "resnet50-cls-source-f32.gguf",
                 .45f, .45f},
                {"yolov5s-resnet50-f16", "YOLOv5s + ResNet50",
                 "yolov5s-source-backbone-f32-f16.gguf",
                 "resnet50-cls-source-f16.gguf", .45f, .45f}};

AICORE_CAPI int aicore_yolo_detect_classify_pipeline_count(void) {
    return int(sizeof(kDetectClassifyPipelines) /
               sizeof(kDetectClassifyPipelines[0]));
}

AICORE_CAPI const aicore_yolo_detect_classify_pipeline_entry*
aicore_yolo_detect_classify_pipeline_at(int index) {
    return index >= 0 && index < aicore_yolo_detect_classify_pipeline_count()
                   ? &kDetectClassifyPipelines[index]
                   : nullptr;
}

AICORE_CAPI const aicore_yolo_detect_classify_pipeline_entry*
aicore_yolo_detect_classify_pipeline_by_id(const char* id) {
    if (id)
        for (const auto& entry : kDetectClassifyPipelines)
            if (std::strcmp(id, entry.id) == 0) return &entry;
    return nullptr;
}

// X-AnyLabeling 52017c6: yolov8n_obb_botsort / yolo11s_obb_botsort.
static const aicore_yolo_tracking_pipeline_entry kTrackingPipelines[] = {
        {"yolov8n-obb-botsort", "YOLOv8n-Obb-BoT-SORT",
         "yolov8n-car-bus-obb-source-f32.gguf", "botsort", "sparseOptFlow", .5f,
         .1f, .6f, 30, .8f, 1, .5f, .25f},
        {"yolo11s-obb-botsort", "YOLO11s-Obb-BoT-SORT",
         "yolo11s-car-bus-obb-source-f32.gguf", "botsort", "sparseOptFlow", .5f,
         .1f, .6f, 30, .8f, 1, .5f, .25f}};

AICORE_CAPI int aicore_yolo_tracking_pipeline_count(void) {
    return int(sizeof(kTrackingPipelines) / sizeof(kTrackingPipelines[0]));
}
AICORE_CAPI const aicore_yolo_tracking_pipeline_entry*
aicore_yolo_tracking_pipeline_at(int index) {
    return index >= 0 && index < aicore_yolo_tracking_pipeline_count()
                   ? &kTrackingPipelines[index]
                   : nullptr;
}
AICORE_CAPI const aicore_yolo_tracking_pipeline_entry*
aicore_yolo_tracking_pipeline_by_id(const char* id) {
    if (id)
        for (const auto& entry : kTrackingPipelines)
            if (std::strcmp(id, entry.id) == 0) return &entry;
    return nullptr;
}

namespace {

// Basename of a path (after the last '/' or '\\'), or the path itself.
static const char* pathBasename(const char* path) {
    const char* slash = std::strrchr(path, '/');
    const char* backslash = std::strrchr(path, '\\');
    const char* last =
            backslash && (!slash || backslash > slash) ? backslash : slash;
    return last ? last + 1 : path;
}

}  // namespace

AICORE_CAPI int aicore_yolo_verify_model(const char* path,
                                         aicore_yolo_verify_report* out) {
    if (out) *out = {};
    if (path == nullptr || path[0] == '\0') return -1;

    // 1. Basename must match a catalog entry.
    const char* base = pathBasename(path);
    const aicore_yolo_model_entry* entry = aicore_yolo_model_by_filename(base);
    if (!entry) return -1;  // out->filename_ok stays 0
    if (out) out->filename_ok = 1;

    std::ifstream in = cloudViewer::utility::filesystem::OpenInputStream(
            path, std::ios::binary);
    if (!in) return -1;
    in.seekg(0, std::ios::end);
    const std::streamoff file_size = in.tellg();
    in.seekg(0, std::ios::beg);

    // 2. Exact byte count (skipped without a published baseline).
    if (entry->size_bytes > 0 &&
        (file_size < 0 ||
         static_cast<uint64_t>(file_size) != entry->size_bytes)) {
        return -1;  // out->size_ok stays 0
    }
    if (out) out->size_ok = 1;

    // 3. SHA-256 (streamed; skipped without a published baseline).
    if (entry->sha256 && entry->sha256[0]) {
        QCryptographicHash hash(QCryptographicHash::Sha256);
        char buf[1 << 16];
        while (in) {
            in.read(buf, sizeof(buf));
            const std::streamsize n = in.gcount();
            if (n > 0) hash.addData(buf, static_cast<int>(n));
        }
        const QByteArray hex = hash.result().toHex();
        if (std::strcmp(hex.constData(), entry->sha256) != 0) {
            return -1;  // out->hash_ok stays 0
        }
    }
    if (out) out->hash_ok = 1;

    // 4. GGUF magic.
    char magic[4] = {};
    in.clear();
    in.seekg(0, std::ios::beg);
    in.read(magic, sizeof(magic));
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        return -1;  // out->magic_ok stays 0
    }
    if (out) out->magic_ok = 1;

    // 5. yolo.task metadata must match the catalog entry.
    // ctx=nullptr: header/metadata read only, no tensor mapping.
    gguf_context* g = ggml_common::open_gguf_file(path, /*no_alloc=*/false,
                                                  nullptr, "yolo_catalog");
    if (!g) return -1;  // out->task_ok stays 0
    std::string task = "detect";
    const int kid = gguf_find_key(g, "yolo.task");
    if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_STRING) {
        const char* v = gguf_get_val_str(g, kid);
        if (v && v[0]) task = v;
    }
    gguf_free(g);
    if (entry->task == nullptr || task != entry->task) {
        return -1;  // out->task_ok stays 0
    }
    if (out) out->task_ok = 1;

    return 0;
}
