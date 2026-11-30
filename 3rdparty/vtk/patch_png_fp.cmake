# VTK 9.3.1 bundles libpng 1.6.37, whose pngpriv.h classic-Mac guard tests
# defined(TARGET_OS_MAC). TargetConditionals.h always defines that macro
# (as 0 or 1), so every macOS compile takes the branch and includes <fp.h>,
# a classic-MacOS header the modern SDK no longer ships (macos-15/Xcode 16
# wheel build: png.c -> pngpriv.h:532 'fp.h' file not found). Upstream
# libpng 1.6.43 (bundled by VTK 9.4) deleted the whole legacy branch and
# includes <math.h> unconditionally; do the same here. Idempotent: patched
# trees are left untouched. The hook is APPLE-only (see
# vtk_build_or_download.cmake) so other platforms keep byte-identical
# sources and their compiler caches stay warm.
set(_pngpriv "${SOURCE_DIR}/ThirdParty/png/vtkpng/pngpriv.h")
if(EXISTS "${_pngpriv}")
    file(READ "${_pngpriv}" _png_text)
    set(_png_original "${_png_text}")
    # Full statement matched (multi-line block) so the patched form never
    # re-matches. [[ ]] brackets keep the backslash line continuations and
    # preprocessor '#' literal.
    string(REPLACE [[#  if (defined(__MWERKS__) && defined(macintosh)) || defined(applec) || \
    defined(THINK_C) || defined(__SC__) || defined(TARGET_OS_MAC)
   /* We need to check that <math.h> hasn't already been included earlier
    * as it seems it doesn't agree with <fp.h>, yet we should really use
    * <fp.h> if possible.
    */
#    if !defined(__MATH_H__) && !defined(__MATH_H) && !defined(__cmath__)
#      include <fp.h>
#    endif
#  else
#    include <math.h>
#  endif]] [[#  include <math.h>]] _png_text "${_png_text}")
    if(NOT _png_text STREQUAL _png_original)
        file(WRITE "${_pngpriv}" "${_png_text}")
        message(STATUS "patch_png_fp: ${_pngpriv}")
    endif()
endif()