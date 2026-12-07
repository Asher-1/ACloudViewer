#!/bin/bash

# Bundle dependency .so files for Qt IFW deploy (Linux).
# NVIDIA CUDA runtime libraries are NOT copied here: the dedicated
# bundle_cuda_runtime.sh (AICore_BUNDLE_CUDA_RUNTIME=ON) ships them into
# lib/cuda-runtime/ so the installer works on driver-only machines.
# libggml-cuda.so always needs libcublas.so.* at runtime (ggml hardwires
# non-quantized matmul to cuBLAS), so keep AICore_BUNDLE_CUDA_RUNTIME=ON
# for CUDA-enabled installers.
# libsystemd MUST stay out of lib/: its symbol version (LIBSYSTEMD_254...)
# drifts per distro, and ACloudViewer.sh exports LD_LIBRARY_PATH before
# calling coreutils (basename/dirname/uname) — a focal/jammy-built
# libsystemd in lib/ crashes those on a noble host (run 40099941829:
# agent-integration 121 tests failed with exit 126, "LIBSYSTEMD_254 not
# found"), while noble-built ones break on older hosts the same way.

should_exclude_lib() {
    local base_name="$1"

    # glibc / base system (always present on target machines)
    case "$base_name" in
        libc.so.*|libdl.so.*|libselinux.so.*|libpthread.so.*|librt.so.*|\
        ld-linux-*.so.*|libdrm.so.*|libdrm_*.so.*|libm.so.*|libstdc++.so.*|\
        libgcc_s.so.*|libutil.so.*|libresolv.so.*|libnss_*.so.*|libnsl.so.*|\
        libsystemd.so.*)
            return 0
            ;;
    esac

    # NVIDIA CUDA runtime — aligned with pack_windows.ps1 filter list:
    # cu*, npp*, nvrtc*, cudnn*, cublas*, cufft*, curand*, cusolver*, cusparse*
    case "$base_name" in
        libcuda.so*|libcudart.so*|libcublas*.so*|libcufft.so*|libcurand.so*|\
        libcusolver*.so*|libcusparse*.so*|libnpp*.so*|libnvrtc.so*|libcudnn.so*|\
        libculibos.so*|libnvjpeg.so*|libnvToolsExt.so*|libnvJitLink.so*|\
        libnccl.so*|libcufile.so*|libcupti.so*)
            return 0
            ;;
    esac

    return 1
}

# ggml dynamic backends (libggml-cpu*.so, libggml-vulkan.so, …) and the shared
# core (libggml, libggml-base, libllama, libmtmd) are copied by
# CopyGgmlBackends / InstallGgmlBackends with their soname symlink chains.
# Running ldd on them only flattens those chains and never discovers dlopen
# modules.
should_skip_pack_target() {
    local base_name="$1"
    case "$base_name" in
        libggml.so*|libggml-base.so*|libggml-cpu*.so|libggml-*.so|libllama.so*|libmtmd.so*)
            return 0
            ;;
    esac
    return 1
}

# Support multiple extra library paths separated by colon
# Convert to absolute paths
if [ -n "$3" ]; then
    EXTRA_LIB_PATHS=""
    IFS=':' read -ra INPUT_PATHS <<< "$3"
    for path in "${INPUT_PATHS[@]}"; do
        if [ -d "$path" ]; then
            abs_path=$(cd "$path" && pwd)
            if [ -n "$EXTRA_LIB_PATHS" ]; then
                EXTRA_LIB_PATHS="$EXTRA_LIB_PATHS:$abs_path"
            else
                EXTRA_LIB_PATHS="$abs_path"
            fi
        else
            echo "Warning: Library path $path does not exist, skipping."
        fi
    done
else
    EXTRA_LIB_PATHS=""
fi

# Array to track processed libraries to avoid infinite recursion
declare -A PROCESSED_LIBS


find_library_in_paths() {
    local lib_name=$1
    local search_paths=$2
    
    # Try each search path
    IFS=':' read -ra PATHS <<< "$search_paths"
    for path in "${PATHS[@]}"; do
        if [ -f "$path/$lib_name" ]; then
            echo "$path/$lib_name"
            return 0
        fi
    done
    return 1
}

copy_real_file_with_symlink_name() {
    local symlink_path=$1
    local target_dir=$2
    local symlink_name=$(basename "$symlink_path")

    local resolved_target=$(readlink -f "$symlink_path")
    if [ -f "$resolved_target" ]; then
        echo "Copying REAL file: $resolved_target as $symlink_name to $target_dir"
        cp -f "$resolved_target" "$target_dir/$symlink_name"
        return 0
    else
        # Try to find in extra library paths
        local found_lib=$(find_library_in_paths "$symlink_name" "$EXTRA_LIB_PATHS")
        if [ -n "$found_lib" ]; then
            local alt_resolved=$(readlink -f "$found_lib")
            cp -f "$alt_resolved" "$target_dir/$symlink_name"
            echo "Copied from alt: $alt_resolved as $symlink_name"
            return 0
        else
            echo "Error: Target not found for symlink $symlink_path"
            return 1
        fi
    fi
}

process_target() {
    local Target=$1
    local LibDir=$2
    local Recursive=${3:-true}  # Default to recursive processing

    # Skip if target doesn't exist or is not executable/library
    if [ ! -f "$Target" ]; then
        echo "Warning: Target $Target does not exist, skipping."
        return
    fi

    # Get base name for tracking
    local target_basename=$(basename "$Target")

    if should_skip_pack_target "$target_basename"; then
        echo "Skip ggml runtime module (already packaged): $Target"
        return
    fi
    
    # Skip if already processed (avoid infinite recursion)
    if [ "${PROCESSED_LIBS[$target_basename]}" = "1" ]; then
        return
    fi
    PROCESSED_LIBS[$target_basename]=1

    echo "Processing dependencies for: $Target"

    # Keep one dependency per line: whitespace is valid in toolkit, Torch,
    # build and install paths. Strip only ldd's trailing load address.
    local -a lib_array
    mapfile -t lib_array < <(LD_LIBRARY_PATH="$LibDir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$Target" 2>/dev/null | sed -n -E \
        -e 's/[[:space:]]+\(0x[[:xdigit:]]+\)[[:space:]]*$//' \
        -e 's/^[[:space:]]*([A-Za-z0-9._+-]+\.so[^ ]*)[[:space:]]*=>[[:space:]]*(\/.*)$/\2/p' \
        -e 's/^[[:space:]]*([A-Za-z0-9._+-]+\.so[^ ]*)[[:space:]]*=>[[:space:]]*not found[[:space:]]*$/\1/p')

    for Variable in "${lib_array[@]}"
    do
        base_name=$(basename "$Variable")
        
        # Skip if already processed
        if [ "${PROCESSED_LIBS[$base_name]}" = "1" ]; then
            continue
        fi
        
        if should_exclude_lib "$base_name"; then
            echo "+++++++++++++Ignore library: $Variable"
            continue
        fi

        local copied_lib=""
        local resolve_fallback=false
        
        if [ -L "$Variable" ]; then
            echo "Add soft dependence: $Variable to $LibDir"
            if copy_real_file_with_symlink_name "$Variable" "$LibDir"; then
                copied_lib="$LibDir/$base_name"
            fi
        elif [ -f "$Variable" ]; then
            echo "Add dependence: $Variable to $LibDir"
            cp "$Variable" "$LibDir"
            copied_lib="$LibDir/$base_name"
        else
            # Library not found, try to find it in extra paths
            local found_lib=$(find_library_in_paths "$base_name" "$EXTRA_LIB_PATHS")
            
            if [ -n "$found_lib" ]; then
                echo "Library not found at $Variable. Found at $found_lib. Copying to $LibDir"
                if [ -L "$found_lib" ]; then
                    copy_real_file_with_symlink_name "$found_lib" "$LibDir"
                else
                    cp -f "$found_lib" "$LibDir"
                fi
                copied_lib="$LibDir/$base_name"
                Variable="$found_lib"
                resolve_fallback=true
            else
                echo "Warning: $Variable not found in any search paths."
            fi
        fi
        
        # ldd already resolves the complete closure in the root ELF's context.
        # Only an unresolved dependency found through our extra paths needs a
        # new lookup, from its source ELF so $ORIGIN retains its meaning.
        if [ "$resolve_fallback" = "true" ] && [ "$Recursive" = "true" ] &&
           [ -n "$copied_lib" ] && [ -f "$copied_lib" ]; then
            process_target "$Variable" "$LibDir" true
        fi
    done
}


if [ -d "$1" ]; then
    LibDir=$2
    # Add the target directory to extra library paths
    target_dir=$(readlink -f "$1")
    if [ -n "$EXTRA_LIB_PATHS" ]; then
        EXTRA_LIB_PATHS="$target_dir:$EXTRA_LIB_PATHS"
    else
        EXTRA_LIB_PATHS="$target_dir"
    fi
    
    echo "Using library search paths: $EXTRA_LIB_PATHS"
    
    for Target in "$1"/*
    do
        if [ -f "$Target" ]; then
            process_target "$Target" "$LibDir"
        fi
    done
else
    LibDir=$2
    Target=$1
    
    # Add the target's directory to extra library paths
    target_dir=$(dirname "$(readlink -f "$Target")")
    if [ -n "$EXTRA_LIB_PATHS" ]; then
        EXTRA_LIB_PATHS="$target_dir:$EXTRA_LIB_PATHS"
    else
        EXTRA_LIB_PATHS="$target_dir"
    fi
    
    echo "Using library search paths: $EXTRA_LIB_PATHS"
    
    process_target "$Target" "$LibDir"
fi
