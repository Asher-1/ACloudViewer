// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

/**
 * @file VtkAnnotationTool.h
 * @brief VTK-based annotation tool for bounding box and point cloud labeling.
 */

// LOCAL
#include <vtkSmartPointer.h>

#include "Tools/ColorTools/VtkPointCloudColorHandlerLUT.h"
#include "qVTK.h"

class vtkPolyData;
class vtkPoints;

// CV_DB_LIB
#include <ecvGenericAnnotationTool.h>

// QT
#include <QObject>
#include <memory>

namespace Visualization {
class VtkVis;
}
class ecvGenericVisualizer3D;

class vtkActor;
class Annotation;
class Annotaions;

/**
 * @class VtkAnnotationTool
 * @brief Annotation tool implementing ecvGenericAnnotationTool for VTK point
 * clouds.
 */
class QVTK_ENGINE_LIB_API VtkAnnotationTool : public ecvGenericAnnotationTool {
    Q_OBJECT
public:
    /// A visualizer is required: the annotation manager, the label buffer and
    /// the picked-annotation state are all bound to a view.
    explicit VtkAnnotationTool(
            ecvGenericVisualizer3D* viewer,
            AnnotationMode mode = AnnotationMode::BOUNDINGBOX);
    virtual ~VtkAnnotationTool() override;

public:  // implemented from ecvGenericAnnotationTool interface
    virtual void setVisualizer(
            ecvGenericVisualizer3D* viewer = nullptr) override;
    virtual bool loadClassesFromFile(const std::string& file) override;
    virtual void getAnnotationLabels(
            std::vector<std::string>& labelList) override;
    virtual bool getCurrentAnnotations(std::vector<int>& annos) const override;
    virtual void initAnnotationLabels(
            const std::vector<std::string>& labelList) override;

    virtual void toggleInteractor() override;
    /// @param pointCloud Input point cloud.
    /// @param viewport Viewport index.
    /// @return true if input was set successfully.
    virtual bool setInputCloud(ccPointCloud* pointCloud,
                               int viewport = 0) override;

    virtual void start() override;
    virtual void stop() override;

    virtual void intersectMode() override;
    virtual void unionMode() override;
    virtual void trimMode() override;
    virtual void resetMode() override;

    /**
     * @brief clear state before load new cloud and annotation
     */
    virtual void reset() override;
    virtual void clear() override;

    /**
     * @brief export annotations
     */
    virtual void exportAnnotations() override;

    virtual void changeAnnotationType(const std::string& type) override;
    virtual void selectExistedAnnotation(const std::string& type) override;
    virtual void updateCloud() override;

    // visibility
    virtual void showAnnotation() override;
    virtual void hideAnnotation() override;
    virtual void showOrigin() override;
    virtual void hideOrigin() override;
    virtual void removeAnnotation() override;

protected:  // implemented from ecvGenericAnnotationTool interface
    virtual void initialize(ecvGenericVisualizer3D* viewer) override;

protected slots:
    void areaPickingEventProcess(const std::vector<int>& new_selected_slice);
    void pickedEventProcess(vtkActor* actor);
    void keyboardEventProcess(const std::string& symKey);

private:
    void showAnnotation(const Annotation* anno);
    void removeAnnotation(Annotation* anno);
    void hideAnnotation(Annotation* anno);

    void changeAnnotationType(Annotation* anno, const std::string& type);
    void setPointSize(const std::string& viewID, int viewport = 0);
    void highlightPoint(std::vector<int>& slice);
    void defaultColorPoint(std::vector<int>& slice);
    void createAnnotationFromSelectPoints(std::string type = "unknown");

    void labelCloudByAnnotations();
    void labelCloudByAnnotation(const Annotation* anno);
    void resetCloudByAnnotation(const Annotation* anno);

    /// Drop the picked-annotation reference; every path that deletes or
    /// replaces annotations must call it so the pointer never dangles.
    void unpickCurrent();

    /**
     * @brief show loaded cloud and annotations
     */
    void refresh();
    void loadDefaultClasses();

    void filterPickedSlice(const std::vector<int>& inSlices,
                           std::vector<int>& outSlices,
                           bool skip = false);

private:
    void fastLabelCloud(const std::vector<int>& inSlices, int label = 0);

private:
    bool m_intersectMode = false;
    bool m_unionMode = false;
    bool m_trimMode = false;

    Visualization::VtkVis* m_viewer = nullptr;

    std::string m_pointcloudFileName;
    std::string m_annotationFileName;

    std::string m_annotationCloudId = "annotationCloud";
    std::string m_baseCloudId;

    /**
     * @brief the loaded cloud
     */
    vtkSmartPointer<vtkPolyData> m_baseCloud;

    /**
     * @brief state of each point to identity color or selectable
     */
    int* m_cloudLabel = nullptr;
    AnnotationColorHandler m_colorHandler;
    std::vector<int> m_last_selected_slice;

    // manage annotations
    std::shared_ptr<Annotaions> m_annoManager;

    // for pick
    Annotation* m_currPickedAnnotation = nullptr;
};
