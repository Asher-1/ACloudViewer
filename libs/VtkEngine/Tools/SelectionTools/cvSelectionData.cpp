// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/**
 * @file cvSelectionData.cpp
 * @brief Implementation of selection data container.
 */

#include "cvSelectionData.h"

// VTK
#include <vtkActor.h>
#include <vtkIdTypeArray.h>
#include <vtkPolyData.h>

// STD
#include <algorithm>

//-----------------------------------------------------------------------------
cvSelectionData::cvSelectionData()
    : m_vtkArray(nullptr), m_fieldAssociation(CELLS) {}

//-----------------------------------------------------------------------------
cvSelectionData::cvSelectionData(vtkIdTypeArray* vtkArray, int association)
    : m_vtkArray(nullptr),
      m_fieldAssociation(static_cast<FieldAssociation>(association)) {
    if (vtkArray) {
        // CRITICAL FIX: Validate array before DeepCopy
        try {
            vtkIdType numTuples = vtkArray->GetNumberOfTuples();
            if (numTuples < 0) {
                // Invalid array
                return;
            }

            m_vtkArray = vtkSmartPointer<vtkIdTypeArray>::New();
            m_vtkArray->DeepCopy(vtkArray);
        } catch (...) {
            // DeepCopy failed - leave m_vtkArray as nullptr
            m_vtkArray = nullptr;
        }
    }
}

//-----------------------------------------------------------------------------
cvSelectionData::cvSelectionData(const QVector<qint64>& ids,
                                 FieldAssociation association)
    : m_vtkArray(nullptr), m_fieldAssociation(association) {
    if (!ids.isEmpty()) {
        m_vtkArray = vtkSmartPointer<vtkIdTypeArray>::New();
        m_vtkArray->SetNumberOfTuples(ids.size());
        for (int i = 0; i < ids.size(); ++i) {
            m_vtkArray->SetValue(i, ids[i]);
        }
    }
}

//-----------------------------------------------------------------------------
cvSelectionData::cvSelectionData(const cvSelectionData& other)
    : m_vtkArray(nullptr),
      m_fieldAssociation(other.m_fieldAssociation),
      m_insideOut(other.m_insideOut),
      m_actorInfos(other.m_actorInfos) {
    if (other.m_vtkArray) {
        // CRITICAL FIX: Validate array before DeepCopy
        try {
            vtkIdType numTuples = other.m_vtkArray->GetNumberOfTuples();
            if (numTuples < 0) {
                // Invalid array
                return;
            }

            m_vtkArray = vtkSmartPointer<vtkIdTypeArray>::New();
            m_vtkArray->DeepCopy(other.m_vtkArray);
        } catch (...) {
            // DeepCopy failed - leave m_vtkArray as nullptr
            m_vtkArray = nullptr;
        }
    }
}

//-----------------------------------------------------------------------------
cvSelectionData& cvSelectionData::operator=(const cvSelectionData& other) {
    if (this != &other) {
        // Copy new data (smart pointer handles cleanup automatically)
        m_fieldAssociation = other.m_fieldAssociation;
        m_insideOut = other.m_insideOut;
        m_actorInfos = other.m_actorInfos;

        if (other.m_vtkArray) {
            // CRITICAL FIX: Validate array before DeepCopy
            try {
                vtkIdType numTuples = other.m_vtkArray->GetNumberOfTuples();
                if (numTuples >= 0) {
                    m_vtkArray = vtkSmartPointer<vtkIdTypeArray>::New();
                    m_vtkArray->DeepCopy(other.m_vtkArray);
                } else {
                    m_vtkArray = nullptr;
                }
            } catch (...) {
                // DeepCopy failed - leave m_vtkArray as nullptr
                m_vtkArray = nullptr;
            }
        } else {
            m_vtkArray = nullptr;
        }
    }
    return *this;
}

//-----------------------------------------------------------------------------
cvSelectionData::~cvSelectionData() {
    // Smart pointer handles cleanup automatically
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionData::sharedCopy() const {
    cvSelectionData snapshot;
    snapshot.m_vtkArray = m_vtkArray;
    snapshot.m_fieldAssociation = m_fieldAssociation;
    snapshot.m_insideOut = m_insideOut;
    snapshot.m_actorInfos = m_actorInfos;
    return snapshot;
}

//-----------------------------------------------------------------------------
bool cvSelectionData::isEmpty() const {
    return !m_vtkArray || m_vtkArray->GetNumberOfTuples() == 0;
}

//-----------------------------------------------------------------------------
int cvSelectionData::count() const {
    if (!m_actorInfos.isEmpty()) {
        int total = 0;
        for (const auto& info : m_actorInfos) total += info.sourceIds.size();
        if (total > 0) return total;
    }
    return m_vtkArray ? m_vtkArray->GetNumberOfTuples() : 0;
}

//-----------------------------------------------------------------------------
QVector<qint64> cvSelectionData::ids() const {
    QVector<qint64> result;
    if (m_vtkArray) {
        vtkIdType numTuples = m_vtkArray->GetNumberOfTuples();
        result.reserve(numTuples);
        for (vtkIdType i = 0; i < numTuples; ++i) {
            result.append(m_vtkArray->GetValue(i));
        }
    }
    return result;
}

//-----------------------------------------------------------------------------
void cvSelectionData::clear() {
    m_vtkArray = nullptr;  // Smart pointer handles cleanup automatically
    m_actorInfos.clear();
    m_insideOut = false;
}

//-----------------------------------------------------------------------------
QString cvSelectionData::fieldTypeString() const {
    return (m_fieldAssociation == CELLS) ? "cells" : "points";
}

//-----------------------------------------------------------------------------
void cvSelectionData::addActorInfo(const cvActorSelectionInfo& info) {
    cvActorSelectionInfo stored = info;
    if (stored.sourceIds.isEmpty() && m_actorInfos.isEmpty()) {
        stored.sourceIds = ids();
    }
    // Keep the primary source IDs and their representation in the same order.
    // Node order/attribute IDs are not a measurement of camera depth.
    m_actorInfos.append(stored);
}

//-----------------------------------------------------------------------------
void cvSelectionData::setActorInfo(vtkActor* actor,
                                   vtkPolyData* polyData,
                                   double zValue) {
    m_actorInfos.clear();

    cvActorSelectionInfo info;
    info.actor = actor;
    info.polyData = polyData;
    info.zValue = zValue;
    info.sourceIds = ids();
    info.selectedIds = ids();

    m_actorInfos.append(info);
}

//-----------------------------------------------------------------------------
cvActorSelectionInfo cvSelectionData::actorInfo(int index) const {
    if (index >= 0 && index < m_actorInfos.size()) {
        return m_actorInfos[index];
    }
    return cvActorSelectionInfo();  // Return empty struct
}

//-----------------------------------------------------------------------------
vtkActor* cvSelectionData::primaryActor() const {
    return m_actorInfos.isEmpty() ? nullptr : m_actorInfos[0].actor;
}

//-----------------------------------------------------------------------------
vtkPolyData* cvSelectionData::primaryPolyData() const {
    return m_actorInfos.isEmpty() ? nullptr : m_actorInfos[0].polyData;
}

//-----------------------------------------------------------------------------
void cvSelectionData::clearActorInfo() { m_actorInfos.clear(); }
