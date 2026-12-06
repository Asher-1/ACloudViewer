// e2e pipeline options: every knob is an explicit field filled by the CLI
// from argv flags. The pipeline reads no process environment, keeping the
// stage contracts discoverable, unit-testable and free of leaked-environment
// failure modes.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "pose_decoder.hpp"  // NativeInstancePose

namespace sam3d {

struct NativeConditionInputs;  // image_preprocess.hpp (in-memory handoff)

// Stage indices reported through E2eOptions::progress. They mirror the
// aicore_sam3d progress contract (stage-level events; step/total optional).
enum E2eStage {
    kStageCondition = 2,
    kStageSsFlow = 3,
    kStageSsDecode = 4,
    kStageSlatFlow = 5,
    kStageGsDecode = 6,
    kStageMeshDecode = 7,
    kStagePbr = 8,
};

// In-memory result sink for callers that want the pipeline artifacts without
// file round-trips (the C API path). When E2eOptions::artifacts is set,
// cmd_e2e fills it alongside (or instead of) the file exports. The splat
// centers use the PLY/world domain (xyz - 0.5, matching the mesh vertices)
// and the colors are display-ready 0..1 (0.5 + SH_C0 * f_dc, clamped).
//
// When E2eOptions::scene_attributes is set, the composer-facing PLY-semantic
// interchange attributes are captured as well. Their values are exactly the
// binary Gaussian PLY row fields (see write_gaussian_ply): the multi-object
// scene composer activates them with the same sigmoid/exp/normalize rules as
// the upstream PLY loader, so a composed scene stays bit-comparable with the
// upstream scene-assemble flow.
struct Sam3dArtifacts {
    int64_t gaussian_count = 0;
    std::vector<float> splat_centers;      // 3 * N
    std::vector<float> splat_rgb;          // 3 * N (display 0..1)
    std::vector<float> mesh_vertices;      // 3 * V
    std::vector<uint32_t> mesh_triangles;  // 3 * F
    //! Official SLatMeshDecoder use_color payload: 6 floats per vertex —
    //! RGB at [0:3] and the learned normal at [3:6], interpolated from the
    //! FlexiCubes feature's color channels (neural-field vertex colors, the
    //! official non-baked GLB color source).
    std::vector<float> mesh_vertex_attributes;  // 6 * V
    // ---- official native PBR assembly outputs (out_pbr + artifact sink) ---
    // The mesh_* fields above are overwritten with the FINAL Y-up simplified
    // mesh when the PBR branch runs; these carry the textured-GLB extras.
    std::vector<float> mesh_normals;        // 3 * V (PBR result; empty otherwise)
    std::vector<float> pbr_texcoords;       // 2 * V, glTF V-flip already applied
    int pbr_texture_width = 0;
    int pbr_texture_height = 0;
    std::vector<uint8_t> pbr_texture_rgba;  // 4 * w * h
    bool has_pbr = false;
    // ---- scene-composer interchange attributes (scene_attributes = true) --
    std::vector<float> splat_sh0;           // 3 * N, raw f_dc (SH coefficient 0)
    std::vector<float> splat_log_scale;     // 3 * N, PLY scale_N (log space)
    std::vector<float> splat_opacity_logit; // N, PLY opacity (logit + bias)
    std::vector<float> splat_rot_ply;       // 4 * N, PLY rot (unnormalized)
    // Official ScaleShiftInvariant pose receipt (the scene composer's
    // make_scene input). Valid only when has_pose is set.
    NativeInstancePose pose{};
    bool has_pose = false;
};

struct E2eOptions {
    std::string models_dir;
    std::string cond_dir;
    std::string noise_dir;
    std::string dbg_dir;
    std::string out_ply;
    std::string out_pbr;
    std::string out_mesh_vertices;
    std::string out_mesh_faces;
    std::string out_pose;
    std::string out_dtype_contract;
    std::string backend = "auto";
    int threads = 8;
    unsigned seed = 0;
    // per-stage weight formats (empty inherits `dtype`)
    std::string dtype = "f32";
    std::string ss_dtype;
    std::string ss_decoder_dtype;
    std::string slat_dtype;
    std::string gs_dtype;
    std::string mesh_dtype;
    // stage selection ("" = full pipeline)
    std::string stage;
    // condition chain
    bool skip_cond = false;          // fused tokens from SAMT
    bool fuser_only = false;         // fuser graph, tokens external
    std::string ss_cond_path;
    std::string slat_cond_path;
    // Condition chain: the image-to-3D production path always sets this; the
    // e2e command exposes it as --cond-manual-attention for parity bisects.
    bool cond_manual_attention = false;
    bool dino_dbg = false;
    std::string dino_dbg_out;
    std::string debug_stage;
    // Comma-separated SS flow tap names (ss_flow_graph tap_names). Taps dump
    // intermediates of the FULL production graph at step 0 without the
    // debug-stage short-circuit, whose truncated node set changes the
    // allocator layout and can shift the computed values themselves.
    std::string debug_taps;
    // SS sampling
    int ss_steps = 25;
    bool ss_flow_only = false;
    bool ss_strict_attention = true;
    bool verify = false;
    // coordinates
    bool reference_coords = false;
    std::string coords_path;
    // SLat sampling
    // 25 steps is the repository's trajectory-gate contract; the official
    // deployment pipeline (pipeline.yaml) runs the distilled 12-step schedule,
    // so the step count is configurable for the deployment-caliber A/B.
    int slat_steps = 25;
    bool dump_slat_steps = false;
    bool slat_flow_only = false;
    bool vulkan_ss_table_cache = false;
    bool vulkan_table_cache = false;
    int debug_slat_forwards = 0;
    bool debug_once = false;
    std::string debug_slat_output;
    // A/B bisect: quantized projection weights consumed directly
    bool keep_quant_gemm = false;
    // A/B bisect: portable attention in the GS decoder even on CUDA
    bool gs_portable_attention = false;
    // Vulkan/CPU path: PyTorch CUDA Philox distribution-block contract
    // (0 = CUDA builds derive it from the active CUDA device, non-CUDA
    // builds use the pinned oracle kPytorchOracleDistributionBlocks;
    // an explicit value overrides both).
    uint32_t philox_blocks = 0;
    // Session reuse: when set, every stage borrows this backend instead of
    // creating and destroying its own. The caller owns the backend and must
    // outlive the cmd_e2e call; stage weights are still uploaded and released
    // per stage exactly as with owned backends. A Backend* is stored raw to
    // keep this header dependency-free.
    void* shared_backend = nullptr;

    // Optional in-memory result sink (C API path). When set, the splat
    // centers/colors and the FlexiCubes mesh are delivered here; the mesh
    // SAMT file exports (out_mesh_vertices/out_mesh_faces) are not required
    // for this and stay a CLI-only boundary.
    Sam3dArtifacts* artifacts = nullptr;

    // In-memory condition inputs (C API path). When set, the full-pipeline
    // stage consumes them directly: cond_dir is not touched and the
    // condition scratch directory (write + re-read round-trip) is skipped.
    // The caller's NativeConditionInputs must outlive the cmd_e2e call.
    const NativeConditionInputs* conditions = nullptr;

    // Run the FlexiCubes mesh decode stage for the in-memory artifact sink
    // without requesting mesh file exports (the file exports alone also
    // trigger the stage). Zero file IO when no export path is set.
    bool decode_mesh = false;

    // Capture the scene-composer interchange attributes (PLY-semantic splat
    // rows + the official pose receipt) into the artifact sink. Raises the
    // per-splat artifact footprint by 44 bytes; off by default because the
    // single-object consumers never read them.
    bool scene_attributes = false;

    // Official native PBR assembly knobs. The branch triggers on a non-empty
    // out_pbr (upstream --pbr-out semantics); these refine the bake (0 = the
    // official 1024 atlas / 2500 Adam/TV steps).
    int pbr_texture_size = 0;
    int pbr_steps = 0;
    // Frozen-input PBR test path (the upstream Vulkan→CUDA interchange): when
    // set, the PBR branch consumes these raw FlexiCubes SAMT tensors and this
    // Gaussian PLY instead of the freshly decoded mesh / the exported PLY.
    // Empty = the normal generation flow. This is what makes the official
    // pbr-assemble A/B (frozen mesh → cleanup → render → bake) possible.
    std::string in_mesh_vertices;
    std::string in_mesh_faces;
    std::string in_ply;

    // Optional stage-level progress reporting. Never invoked from multiple
    // threads: cmd_e2e is single-threaded across its stage boundaries.
    std::function<void(int stage, int step, int total)> progress;
};

int cmd_e2e(const E2eOptions& opt);

}  // namespace sam3d
