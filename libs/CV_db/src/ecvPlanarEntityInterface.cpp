// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "ecvPlanarEntityInterface.h"

// Local
#include "ecvCone.h"
#include "ecvCylinder.h"
#include "ecvGenericGLDisplay.h"
#include "ecvViewManager.h"

// Qt
#include <QSharedPointer>

ccPlanarEntityInterface::ccPlanarEntityInterface()
    : m_showNormalVector(false), m_uniqueId(0) {}

// unit normal representation
static QSharedPointer<ccCylinder> c_unitNormalSymbol(0);
static QSharedPointer<ccCone> c_unitNormalHeadSymbol(0);
static const QString SEPARATOR = "_";

ccPlanarEntityInterface::ccPlanarEntityInterface(unsigned int id)
    : m_showNormalVector(false), m_uniqueId(id) {}

void ccPlanarEntityInterface::glDrawNormal(CC_DRAW_CONTEXT& context,
                                           const CCVector3& pos,
                                           float scale,
                                           const ecvColor::Rgb* color /*=0*/) {
    // get the set of OpenGL functions (version 2.1)

    if (ecvViewManager::instance().activeWidget() == nullptr) return;

    if (!c_unitNormalSymbol) {
        c_unitNormalSymbol = QSharedPointer<ccCylinder>(
                new ccCylinder(0.02f, 0.9f, 0, "UnitNormal", 12));
        // Colorless template: the arrow color is applied per-entity on the
        // actor property (defaultMeshColor sync), never baked into the
        // shared geometry — this keeps one convertible template for all
        // facets regardless of their individual colors.
        c_unitNormalSymbol->showColors(false);
        c_unitNormalSymbol->setVisible(true);
        c_unitNormalSymbol->setEnabled(true);
        c_unitNormalSymbol->setFixedId(true);
    }
    if (!c_unitNormalHeadSymbol) {
        c_unitNormalHeadSymbol = QSharedPointer<ccCone>(
                new ccCone(0.05f, 0.0f, 0.1f, 0, 0, 0, "UnitNormalHead", 12));
        c_unitNormalHeadSymbol->showColors(false);
        c_unitNormalHeadSymbol->setVisible(true);
        c_unitNormalHeadSymbol->setEnabled(true);
        c_unitNormalHeadSymbol->setFixedId(true);
    }

    // IDs depend on the symbols' view IDs, so they must be computed AFTER
    // the lazy creation above — on the very first call the symbols do not
    // exist yet and an earlier computation left both IDs empty, sending
    // the first facet's arrow pose to a wrong (empty-ID) actor.
    m_bodyId = QString::number(m_uniqueId) + SEPARATOR +
               c_unitNormalSymbol->getViewId();
    m_headId = QString::number(m_uniqueId) + SEPARATOR +
               c_unitNormalHeadSymbol->getViewId();

    // Retained-mode: the arrow actors persist across frames and are only
    // removed when the normal is hidden (or the entity is deleted). The
    // previous unconditional per-frame removal forced a full polydata
    // conversion + actor/VBO rebuild for EVERY facet on EVERY redraw.
    if (!normalVectorIsShown()) {
        clearNormalVector(context);
        return;
    }

    // build-up the normal representation own 'context'
    CC_DRAW_CONTEXT normalContext = context;
    // we must remove the 'push name flag' so that the primitives don't push
    // their own!
    normalContext.drawingFlags &= (~CC_ENTITY_PICKING);
    normalContext.drawingFlags |= CC_DRAW_INSTANCE_OPACITY;

    // Color travels through the per-frame actor-property sync instead of
    // a temp color on the shared template mesh. ccMesh::draw re-derives
    // defaultMeshColor from defaultMeshFrontDiff for colorless meshes, so
    // pin the front diffuse too or the arrow falls back to the default
    // mesh color.
    const ecvColor::Rgb arrowColor = color ? *color : ecvColor::green;
    normalContext.defaultMeshColor = arrowColor;
    normalContext.defaultMeshFrontDiff = ecvColor::FromRgbub(arrowColor);

    c_unitNormalSymbol->setRedraw(true);
    c_unitNormalHeadSymbol->setRedraw(true);

    CCVector3 posVec(pos.x, pos.y, pos.z);
    normalContext.transformInfo.setTranslationStart(posVec);
    CCVector3 direction(0, 0, PC_ONE * scale);

    ccGLMatrixd mat = ccGLMatrixd(
            ccGLMatrix::FromToRotation(CCVector3(0, 0, PC_ONE), getNormal())
                    .data());
    mat.applyRotation(direction);
    normalContext.transformInfo.setTransformation(mat, false, false);

    // ccGL::Scale(glFunc, scale, scale, scale);
    normalContext.transformInfo.setScale(CCVector3(scale, scale, scale));

    // glFunc->glTranslatef(0, 0, 0.45f);
    normalContext.transformInfo.setTranslationEnd(0.45f * direction);
    normalContext.viewID = m_bodyId;
    c_unitNormalSymbol->draw(normalContext);

    // glFunc->glTranslatef(0, 0, 0.45f);
    normalContext.transformInfo.setTranslationEnd(0.9f * direction);
    normalContext.viewID = m_headId;
    c_unitNormalHeadSymbol->draw(normalContext);

    // Light overrides belong to instances, never to the shared geometry.
    if (context.display) {
        setNormalVectorLightIntensity(context.display,
                                      context.display->getObjectLightIntensity(
                                              QString::number(m_uniqueId)));
    }
}

void ccPlanarEntityInterface::setNormalVectorOpacity(
        ecvGenericGLDisplay* display, double opacity) {
    if (!display || !normalVectorIsShown() || m_bodyId.isEmpty()) return;
    PROPERTY_PARAM param(nullptr, opacity);
    param.entityType = ENTITY_TYPE::ECV_MESH;
    for (const auto& id : {m_bodyId, m_headId}) {
        param.viewId = id;
        display->changeEntityProperties(param);
    }
}

void ccPlanarEntityInterface::setNormalVectorLightIntensity(
        ecvGenericGLDisplay* display, double intensity) {
    if (!display || !normalVectorIsShown() || m_bodyId.isEmpty()) return;
    for (const auto& id : {m_bodyId, m_headId})
        display->setObjectLightIntensity(id, intensity, false);
}

void ccPlanarEntityInterface::clearNormalVector(CC_DRAW_CONTEXT& context) {
    context.removeEntityType = ENTITY_TYPE::ECV_MESH;
    if (c_unitNormalSymbol) {
        context.removeViewID = m_bodyId;
        if (context.display) context.display->removeEntities(context);
    }
    if (c_unitNormalHeadSymbol) {
        context.removeViewID = m_headId;
        if (context.display) context.display->removeEntities(context);
    }
}
