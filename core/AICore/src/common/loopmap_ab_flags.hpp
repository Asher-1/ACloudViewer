// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Same-binary A/B control arms for the LoopMap fast paths. These toggles are
// diagnostic knobs used by benchmark/parity gates only: production runs never
// set them and default behavior is unchanged. The environment reads live in
// the sanctioned common bridge (ggml_env_bridge.cpp); task modules call this
// interface only.

#pragma once

namespace aicore {

/** Returns true when the named LoopMap A/B control variable is set. */
bool loopmap_ab_control_enabled(const char* name);

}  // namespace aicore
