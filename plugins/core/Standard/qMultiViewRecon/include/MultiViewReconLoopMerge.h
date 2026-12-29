// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Incremental LoopMap result merge shared by the plugin's DB append path and
// the LoopMap Studio append path. Old pass records are preserved verbatim;
// only unseen pass steps are appended. The resulting K_stop is the highest
// pass step of the merged list (the new endpoint) and every pass's isStop
// flag is relabelled accordingly.

#pragma once

#include <algorithm>
#include <vector>

#include "MultiViewReconWorker.h"

namespace MultiViewReconLoopMerge {

inline int highestPassStep(const MultiViewReconResult& result) {
    int highest = 0;
    for (const MultiViewReconLoopPass& pass : result.loopPasses) {
        highest = std::max(highest, pass.step);
    }
    return highest;
}

/** Appends the continuation delta's new decoded passes to \p merged.
 *  Existing passes (same step) stay untouched; the delta's full signal
 *  history and loop metadata are carried forward and K_stop is relabelled to
 *  the highest step of the merged list. Returns false when there is nothing
 *  to merge. */
inline bool appendLoopResult(MultiViewReconResult* merged,
                             const MultiViewReconResult& delta) {
    if (merged == nullptr || delta.loopPasses.isEmpty()) return false;
    if (!delta.modelPath.isEmpty()) merged->modelPath = delta.modelPath;
    if (!delta.modelVariant.isEmpty())
        merged->modelVariant = delta.modelVariant;
    if (!delta.resolvedDevice.isEmpty())
        merged->resolvedDevice = delta.resolvedDevice;
    if (!delta.sourcePath.isEmpty()) merged->sourcePath = delta.sourcePath;
    if (!delta.sourceLabel.isEmpty()) merged->sourceLabel = delta.sourceLabel;
    if (delta.sourceFps > 0.0) merged->sourceFps = delta.sourceFps;
    if (!delta.sourceFrameIndices.isEmpty())
        merged->sourceFrameIndices = delta.sourceFrameIndices;
    if (!delta.frameLabels.isEmpty()) merged->frameLabels = delta.frameLabels;
    if (!delta.loopImages.isEmpty()) merged->loopImages = delta.loopImages;
    if (!delta.loopSignals.isEmpty()) merged->loopSignals = delta.loopSignals;
    merged->loopStopped = delta.loopStopped;
    if (delta.loopExecutedSteps > 0)
        merged->loopExecutedSteps =
                std::max(merged->loopExecutedSteps, delta.loopExecutedSteps);
    if (delta.loopMaxSteps > 0) {
        merged->loopMaxSteps = delta.loopMaxSteps;
        merged->loopCutoff = delta.loopCutoff;
        merged->loopPatience = delta.loopPatience;
        merged->loopDecodeAll = delta.loopDecodeAll;
        merged->loopNumGpus = delta.loopNumGpus;
        merged->loopPatchesPerFrame = delta.loopPatchesPerFrame;
        merged->loopAccelerateResolved = delta.loopAccelerateResolved;
        merged->loopMemoryResolved = delta.loopMemoryResolved;
        merged->loopKeyframeStride = delta.loopKeyframeStride;
        merged->loopKeyframeTokenBudget = delta.loopKeyframeTokenBudget;
        merged->loopKeyframeMaxKeyframes = delta.loopKeyframeMaxKeyframes;
        merged->loopKeyframeHz = delta.loopKeyframeHz;
        merged->loopKeyframeMinKeyframeHz = delta.loopKeyframeMinKeyframeHz;
        merged->loopLoadSeconds = delta.loopLoadSeconds;
        merged->loopLoopSeconds = delta.loopLoopSeconds;
    }
    if (delta.loopStateReused) merged->loopStateReused = true;
    if (!delta.loopContinueMode.isEmpty())
        merged->loopContinueMode = delta.loopContinueMode;
    if (delta.loopStateSaved) merged->loopStateSaved = true;
    if (!delta.loopStatePath.isEmpty())
        merged->loopStatePath = delta.loopStatePath;
    if (!delta.loopStateMetaPath.isEmpty())
        merged->loopStateMetaPath = delta.loopStateMetaPath;
    if (!delta.loopModelDigest.isEmpty())
        merged->loopModelDigest = delta.loopModelDigest;
    if (!delta.loopInputDigest.isEmpty())
        merged->loopInputDigest = delta.loopInputDigest;
    if (!delta.referenceFrame.isEmpty()) {
        merged->referenceFrame = delta.referenceFrame;
        merged->referenceScale = delta.referenceScale;
        for (int k = 0; k < 3; ++k)
            merged->referenceOffset[k] = delta.referenceOffset[k];
    }
    if (delta.loopAnchored && delta.loopAnchorR.size() == 9 &&
        delta.loopAnchorT.size() == 3) {
        merged->loopAnchored = true;
        merged->loopAnchorR = delta.loopAnchorR;
        merged->loopAnchorT = delta.loopAnchorT;
        merged->loopAnchorS = delta.loopAnchorS;
    }
    if (delta.loopSlam) {
        merged->loopSlam = true;
        if (delta.loopSourceFrameCount > 0)
            merged->loopSourceFrameCount = delta.loopSourceFrameCount;
        if (!delta.loopKeyframePositions.isEmpty())
            merged->loopKeyframePositions = delta.loopKeyframePositions;
        if (!delta.loopTimestamps.isEmpty())
            merged->loopTimestamps = delta.loopTimestamps;
        if (!delta.loopTimestampSource.isEmpty())
            merged->loopTimestampSource = delta.loopTimestampSource;
        if (!delta.loopSequenceLabels.isEmpty())
            merged->loopSequenceLabels = delta.loopSequenceLabels;
    }
    if (!delta.gtTrajectoryPoints.isEmpty())
        merged->gtTrajectoryPoints = delta.gtTrajectoryPoints;

    QVector<int> existingSteps;
    existingSteps.reserve(merged->loopPasses.size());
    for (const MultiViewReconLoopPass& pass : merged->loopPasses) {
        existingSteps.append(pass.step);
    }
    for (const MultiViewReconLoopPass& pass : delta.loopPasses) {
        if (existingSteps.contains(pass.step)) continue;
        merged->loopPasses.append(pass);
        existingSteps.append(pass.step);
    }
    std::sort(merged->loopPasses.begin(), merged->loopPasses.end(),
              [](const MultiViewReconLoopPass& a,
                 const MultiViewReconLoopPass& b) { return a.step < b.step; });
    const int stopStep = highestPassStep(*merged);
    for (MultiViewReconLoopPass& pass : merged->loopPasses) {
        pass.isStop = pass.step == stopStep;
    }
    merged->loopStopStep = stopStep;
    if (merged->loopExecutedSteps < stopStep)
        merged->loopExecutedSteps = stopStep;
    if (merged->loopMaxSteps < stopStep) merged->loopMaxSteps = stopStep;
    return true;
}

}  // namespace MultiViewReconLoopMerge
