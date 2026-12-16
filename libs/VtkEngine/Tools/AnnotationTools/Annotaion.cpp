// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/**
 * @file Annotaion.cpp
 * @brief Implementation of annotation tools with box widgets.
 */

#include <Tools/AnnotationTools/Annotaion.h>
#include <Tools/AnnotationTools/vtkBoxWidgetAnnotationCallback.h>
#include <VTKExtensions/Points/vtkAnnotationBoxSource.h>
#include <VTKExtensions/Widgets/vtkBalloonWidgetOwnedTimer.h>
#include <VTKExtensions/Widgets/vtkBoxWidgetRestricted.h>
#include <vtkActor.h>
#include <vtkBalloonRepresentation.h>
#include <vtkBalloonWidget.h>
#include <vtkCellData.h>
#include <vtkFloatArray.h>
#include <vtkLookupTable.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataMapper.h>
#include <vtkProperty.h>
#include <vtkTransform.h>

// CV_CORE_LIB
#include <CVLog.h>
#include <CVTools.h>

// CV_DB_LIB
#include <ecvColorTypes.h>

#ifdef USE_TBB
#include <tbb/parallel_for.h>
#endif

// SYSTEM
#include <QFile>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>

using namespace std;

// static variable
std::vector<std::string>* Annotation::types = nullptr;

Annotation::Annotation(const std::vector<int>& slice, std::string type_) {
    assert(!slice.empty());
    this->type = type_;
    this->m_slice.clear();
    this->m_slice.assign(slice.begin(), slice.end());
    this->actor = nullptr;
    this->boxWidget = nullptr;
}

Annotation::Annotation(const BoxLabel& label, bool visible_, bool lock_)
    : visible(visible_), lock(lock_) {
    // type
    type = label.type;

    // init variable
    initial();

    // apply transform
    vtkSmartPointer<vtkTransform> cubeTransform =
            vtkSmartPointer<vtkTransform>::New();
    cubeTransform->PostMultiply();
    cubeTransform->Scale(label.detail.length, label.detail.width,
                         label.detail.height);
    cubeTransform->RotateY(label.detail.yaw * 180 / vtkMath::Pi());
    cubeTransform->Translate(label.detail.center_x, label.detail.center_y,
                             label.detail.center_z);

    applyTransform(cubeTransform);
}

Annotation::Annotation(vtkPoints* points,
                       vector<int>& slice,
                       std::string type_) {
    double p1[3];
    double p2[3];
    ComputeOBB(points, slice, p1, p2);
    BoxLabel label(p1, p2, type_);

    setAnchorPoint(points, slice);

    this->type = type_;

    this->m_slice.clear();
    this->m_slice.assign(slice.begin(), slice.end());

    // init variable
    initial();

    // apply transform
    vtkSmartPointer<vtkTransform> cubeTransform =
            vtkSmartPointer<vtkTransform>::New();
    cubeTransform->PostMultiply();
    cubeTransform->Scale(label.detail.length, label.detail.width,
                         label.detail.height);
    cubeTransform->RotateY(label.detail.yaw * 180 / vtkMath::Pi());
    cubeTransform->Translate(label.detail.center_x, label.detail.center_y,
                             label.detail.center_z);

    applyTransform(cubeTransform);
}

Annotation::~Annotation() {
    // release anchorPoints
    for (auto p : anchorPoints) {
        delete[] p;
    }
    anchorPoints.clear();
}

void Annotation::initial() {
    // Cube
    source = vtkSmartPointer<vtkAnnotationBoxSource>::New();
    mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputConnection(source->GetOutputPort());
    actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);
    colorAnnotation();
}

void Annotation::colorAnnotation(int color_index) {
    if (!this->actor) return;

    vtkSmartPointer<vtkLookupTable> lut =
            vtkSmartPointer<vtkLookupTable>::New();
    lut->SetNumberOfTableValues(2);
    lut->Build();
    if (color_index < 0) {
        ecvColor::Rgb c = ecvColor::LookUpTable::at(GetTypeIndex(type));
        lut->SetTableValue(0, c.r / 255.0, c.g / 255.0, c.b / 255.0, 0);
        lut->SetTableValue(1, c.r / 255.0, c.g / 255.0, c.b / 255.0, 1);
    } else {
        // pcl::RGB c = pcl::GlasbeyLUT::at(color_index);
        ecvColor::Rgb c = ecvColor::LookUpTable::at(
                static_cast<std::size_t>(color_index));
        lut->SetTableValue(0, c.r / 255.0, c.g / 255.0, c.b / 255.0, 0);
        lut->SetTableValue(1, c.r / 255.0, c.g / 255.0, c.b / 255.0, 1);
    }

    vtkSmartPointer<vtkFloatArray> cellData =
            vtkSmartPointer<vtkFloatArray>::New();
    cellData->SetNumberOfValues(18);

    // line color
    for (int i = 0; i < 12; i++) {
        cellData->SetValue(i, 1);
    }

    // face color
    for (int i = 0; i < 6; i++) {
        cellData->SetValue(12 + i, 0);
    }

    // plusX face
    cellData->SetValue(12, 1);

    source->Update();
    source->GetOutput()->GetCellData()->SetScalars(cellData);

    actor->GetProperty()->SetLineWidth(2);
    actor->GetProperty()->SetLighting(false);

    mapper->SetLookupTable(lut);
}

void Annotation::setAnchorPoint(vtkPoints* points,
                                const std::vector<int>& slice) {
    if (!points || points->GetNumberOfPoints() == 0 || slice.empty()) return;

    int num = static_cast<int>(slice.size());
    anchorPoints.clear();
    anchorPoints.resize(slice.size());

    if (num != 0) {
#ifdef USE_TBB
        tbb::parallel_for(
                0, num,
                [&](int dataIndex)
#else

#if defined(_OPENMP)
#pragma omp parallel for
#endif
        for (int dataIndex = 0; dataIndex < num; ++dataIndex)
#endif
                {
                    double* p = new double[3];
                    vtkIdType idx = static_cast<vtkIdType>(
                            slice[static_cast<std::size_t>(dataIndex)]);
                    points->GetPoint(idx, p);
                    anchorPoints[static_cast<std::size_t>(dataIndex)] = p;
                }
#ifdef USE_TBB
        );
#endif
    }
}

BoxLabel Annotation::getBoxLabel() {
    BoxLabel label;
    label.type = type;

    // Semantic annotations (built from a slice only) carry no geometry; return
    // the typed default label instead of dereferencing a null transform.
    if (!transform) return label;

    double p[3];
    double s[3];
    double o[3];
    transform->GetPosition(p);
    transform->GetScale(s);
    transform->GetOrientation(o);
    memcpy(label.data, p, 3 * sizeof(double));
    memcpy(label.data + 3, s, 3 * sizeof(double));
    label.detail.yaw = o[1] / 180 * vtkMath::Pi();
    return label;
}

void Annotation::applyTransform(vtkSmartPointer<vtkTransform> t) {
    if (this->actor) {
        if (t == transform) return;

        transform = t;
        actor->SetUserTransform(t);
    }
}

void Annotation::picked(vtkRenderWindowInteractor* interactor) {
    // enable box widget
    if (!this->actor) return;

    // enable box widget
    if (!boxWidget) {
        boxWidget = vtkSmartPointer<vtkBoxWidgetRestricted>::New();
        boxWidgetCallback0 = vtkSmartPointer<vtkBoxWidgetCallback0>::New();
        boxWidgetCallback0->setAnno(this);
        boxWidgetCallback1 = vtkSmartPointer<vtkBoxWidgetCallback1>::New();
        boxWidgetCallback1->setAnno(this);

        boxWidget->SetInteractor(interactor);
        // boxWidget->SetProp3D( cubeActor );
        // boxWidget->SetPlaceFactor( 1.25 ); // Make the box 1.25x larger than
        // the actor boxWidget->PlaceWidget();

        // default is [-0.5, 0.5], NOTE
        // [-1,1] makes boxwidget fit to annotion,
        // but [-0.5, 0.5] should be in the correct way, may be some bug
        double bounds[6] = {-1, 1, -1, 1, -1, 1};
        boxWidget->PlaceWidget(bounds);

        boxWidget->SetHandleSize(0.01);
        boxWidget->GetOutlineProperty()->SetAmbientColor(1.0, 0.0, 0.0);
        boxWidget->AddObserver(vtkCommand::InteractionEvent,
                               boxWidgetCallback0);
        boxWidget->AddObserver(vtkCommand::EndInteractionEvent,
                               boxWidgetCallback1);
    }

    vtkSmartPointer<vtkTransform> t = vtkSmartPointer<vtkTransform>::New();
    t->DeepCopy(actor->GetUserTransform());
    boxWidget->SetTransform(t);
    boxWidget->On();
}

void Annotation::unpicked() {
    if (this->boxWidget) {
        boxWidget->Off();
    }
}

void Annotation::adjustToAnchor() {
    if (anchorPoints.size() == 0) return;

    transform->GetPosition(center);

    double r[3], x[3], z[3], y[3] = {0, 1, 0};
    double s[3];  // scale

    transform->GetOrientation(r);
    // direction
    z[0] = std::sin(vtkMath::RadiansFromDegrees(r[1]));
    z[1] = 0;
    z[2] = std::cos(vtkMath::RadiansFromDegrees(r[1]));
    vtkMath::Cross(y, z, x);

    double scs[2];
    s[0] = computeScaleAndCenterShift(x, scs);
    vtkMath::MultiplyScalar(x, scs[1]);
    s[1] = computeScaleAndCenterShift(y, scs);
    vtkMath::MultiplyScalar(y, scs[1]);
    s[2] = computeScaleAndCenterShift(z, scs);
    vtkMath::MultiplyScalar(z, scs[1]);

    // apply center shift
    vtkMath::Add(center, x, center);
    vtkMath::Add(center, y, center);
    vtkMath::Add(center, z, center);

    vtkSmartPointer<vtkTransform> t = vtkSmartPointer<vtkTransform>::New();
    t->Translate(center);
    t->RotateY(r[1]);
    t->Scale(s);

    // The widget only exists while the annotation is picked; the anchor fit
    // itself is independent of it.
    if (boxWidget) boxWidget->SetTransform(t);
    applyTransform(t);
}

std::string Annotation::getType() const { return type; }

const std::vector<int>& Annotation::getSlice() const { return m_slice; }

void Annotation::setType(const std::string value) {
    if (value != type) {
        type = value;
        if (this->actor) {
            colorAnnotation();
        }
    }
}

vtkSmartPointer<vtkActor> Annotation::getActor() const { return actor; }

double Annotation::computeScaleAndCenterShift(double o[], double scs[]) {
    vtkMath::Normalize(o);

    double a, b;
    a = -std::numeric_limits<double>::max();
    b = std::numeric_limits<double>::max();

    double t[3];
    for (auto x : anchorPoints) {
        vtkMath::Subtract(x, this->center, t);
        double s = vtkMath::Dot(t, o);
        a = std::max(a, s);
        b = std::min(b, s);
    }
    scs[0] = a - b;
    scs[1] = (a + b) / 2;
    return a - b;
}

std::vector<std::string>* Annotation::GetTypes() {
    if (!types) {
        types = new vector<string>();
    }

    return types;
}

std::size_t Annotation::GetTypeIndex(std::string type_) {
    std::vector<std::string>* registry = GetTypes();
    for (std::size_t i = 0; i < registry->size(); i++) {
        if (registry->at(i) == type_) return i;
    }

    registry->push_back(type_);
    return registry->size() - 1;
}

std::string Annotation::GetTypeByIndex(size_t index) {
    if (!types || index >= types->size()) {
        return "";
    }

    return types->at(index);
}

void Annotation::ComputeOBB(vtkPoints* points,
                            std::vector<int>& slice,
                            double p1[3],
                            double p2[3]) {
    p1[0] = std::numeric_limits<double>::max();
    p1[1] = std::numeric_limits<double>::max();
    p1[2] = std::numeric_limits<double>::max();

    p2[0] = -std::numeric_limits<double>::max();
    p2[1] = -std::numeric_limits<double>::max();
    p2[2] = -std::numeric_limits<double>::max();

    for (auto i : slice) {
        double pt[3];
        points->GetPoint(static_cast<vtkIdType>(i), pt);
        p1[0] = std::min(p1[0], pt[0]);
        p1[1] = std::min(p1[1], pt[1]);
        p1[2] = std::min(p1[2], pt[2]);

        p2[0] = std::max(p2[0], pt[0]);
        p2[1] = std::max(p2[1], pt[1]);
        p2[2] = std::max(p2[2], pt[2]);
    }
}

Annotaions::Annotaions(vtkRenderWindowInteractor* interactor)
    : m_interactor(interactor) {
    if (interactor && !m_balloonWidget) {
        vtkSmartPointer<vtkBalloonRepresentation> balloonRep =
                vtkSmartPointer<vtkBalloonRepresentation>::New();
        balloonRep->SetBalloonLayoutToImageRight();

        m_balloonWidget = vtkBalloonWidgetOwnedTimer::New();
        m_balloonWidget->SetInteractor(interactor);
        m_balloonWidget->SetRepresentation(balloonRep);
        m_balloonWidget->On();
    }
}

Annotaions::~Annotaions() {
    // The collection owns its annotations and the label buffer; release() only
    // frees the buffer and the type registry, so drop the annotations first.
    clear();
    release();
}

void Annotaions::preserve(size_t num) {
    if (num != 0) {
        delete[] m_labeledCloudIndex;
        m_capacity = num;
        m_labeledCloudIndex = new int[m_capacity];
    }
    if (m_labeledCloudIndex && m_capacity > 0) {
        memset(m_labeledCloudIndex, 0, m_capacity * sizeof(int));
    }
}

void Annotaions::release() {
    if (m_labeledCloudIndex) {
        delete[] m_labeledCloudIndex;
        m_labeledCloudIndex = nullptr;
    }

    if (m_balloonWidget) {
        m_balloonWidget->Off();
    }
    m_capacity = 0;

    if (Annotation::types) {
        delete Annotation::types;
        Annotation::types = nullptr;
    }
}

void Annotaions::add(Annotation* anno) {
    if (!anno) return;

    // add balloon tip
    if (m_balloonWidget) {
        m_balloonWidget->AddBalloon(anno->getActor(), anno->getType().c_str(),
                                    nullptr);
    }

    // update internal labels
    updateLabels(anno, false);
    // add this anno to annotation manager
    m_annotations.push_back(anno);
}

void Annotaions::remove(Annotation* anno) {
    if (!anno) return;
    if (m_balloonWidget) {
        m_balloonWidget->RemoveBalloon(anno->getActor());
    }
    // reset internal labels
    updateLabels(anno, true);
    m_annotations.erase(
            std::remove(m_annotations.begin(), m_annotations.end(), anno),
            m_annotations.end());
    // add() takes ownership and clear() deletes; remove() must too, otherwise
    // every removed annotation leaks.
    delete anno;
}

void Annotaions::clear() {
    for (auto p : m_annotations) {
        if (m_balloonWidget) {
            m_balloonWidget->RemoveBalloon(p->getActor());
        }
        delete p;
    }
    m_annotations.clear();
    preserve();
}

std::size_t Annotaions::getSize() { return m_annotations.size(); }

void Annotaions::updateLabels(Annotation* anno, bool resetFlag) {
    if (!anno) return;

    int num = static_cast<int>(anno->getSlice().size());
    if (!m_labeledCloudIndex || num == 0) return;

    // GetTypeIndex auto-registers: resolving it on the reset path would
    // resurrect a type that initAnnotationLabels just dropped from the class
    // set.
    const int label = resetFlag ? 0
                                : static_cast<int>(Annotation::GetTypeIndex(
                                          anno->getType()));
#ifdef USE_TBB
    tbb::parallel_for(
            0, num,
            [&](int dataIndex)
#else

#if defined(_OPENMP)
#pragma omp parallel for
#endif
    for (int dataIndex = 0; dataIndex < num; ++dataIndex)
#endif
            {
                const int idx =
                        anno->getSlice()[static_cast<std::size_t>(dataIndex)];
                // The slice may outlive a re-input cloud with fewer points;
                // never write past the label buffer.
                if (idx < 0 || static_cast<size_t>(idx) >= m_capacity) continue;
                m_labeledCloudIndex[idx] = label;
            }
#ifdef USE_TBB
    );
#endif
}

typedef map<size_t, std::vector<int>> AnnotationMap;

void Annotaions::loadAnnotations(string filename, int mode) {
    // Drop any previous collection (and its labels/balloons) before reloading;
    // clear() owns deletion, a bare vector::clear() would leak the annotations.
    clear();

    if (mode == 0)  // semantic annotation
    {
        CVTools::TimeStart();
        std::vector<size_t> indices;
        if (!CVTools::QMappingReader(filename, indices)) {
            return;
        }

        AnnotationMap annotationsMap;
        size_t i = 0;
        for (i = 0; i < indices.size(); ++i) {
            if (annotationsMap.find(indices[i]) == annotationsMap.end()) {
                annotationsMap[indices[i]] = vector<int>();
            }
            annotationsMap[indices[i]].push_back(static_cast<int>(i));
        }

        CVLog::Print(QString("loadAnnotations: finish cost %1 s")
                             .arg(CVTools::TimeOff()));
        if (i != m_capacity) {
            CVLog::Warning("label files are probably corrupted and drop it!");
            return;
        }

        if (!annotationsMap.empty()) {
            for (AnnotationMap::iterator iter_int = annotationsMap.begin();
                 iter_int != annotationsMap.end(); iter_int++) {
                size_t typeIndex = iter_int->first;
                string type = Annotation::GetTypeByIndex(typeIndex);
                if (type == "") continue;
                vector<int> slice = iter_int->second;
                add(new Annotation(slice, type));
            }
        }

    } else if (mode == 1)  // bbox annotation
    {
        std::ifstream input(filename.c_str(), std::ios::binary | std::ios::ate);
        if (!input.good()) {
            CVLog::Error(
                    QString("Cannot open file : %1").arg(filename.c_str()));
            return;
        }
        const auto bytes = input.tellg();
        if (bytes < 0) return;
        std::string contents(static_cast<size_t>(bytes), '\0');
        input.seekg(0);
        if (!input.read(contents.data(), bytes)) return;
        m_annotations.reserve(contents.size() / 96 + 1);
        const char* cursor = contents.c_str();
        const auto skipSpace = [&]() {
            while (std::isspace(static_cast<unsigned char>(*cursor))) ++cursor;
        };
        while (true) {
            skipSpace();
            if (!*cursor) break;
            const char* begin = cursor;
            while (*cursor &&
                   !std::isspace(static_cast<unsigned char>(*cursor)))
                ++cursor;
            BoxLabel label;
            label.type.assign(begin, cursor);
            for (int j = 0; j < 7; ++j) {
                skipSpace();
                char* end = nullptr;
                label.data[j] = std::strtod(cursor, &end);
                if (end == cursor) return;
                cursor = end;
            }
            add(new Annotation(label));
        }
    }
}

void Annotaions::saveAnnotations(string filename, int mode) {
    if (m_annotations.empty()) return;

    // #ifdef _WIN32
    //	CVTools::TimeStart();
    //	std::string ss;
    //	if (mode == 0) // semantic annotation
    //	{
    //		for (size_t i = 0; i < m_capacity; ++i)
    //		{
    //			ss += (std::to_string(m_labeledCloudIndex[i]) + "\n");
    //		}
    //	}
    //	else if (mode == 1) // bbox annotation
    //	{
    //		for (auto anno : m_annotations) {
    //			ss += (anno->getBoxLabel().toString() + "\n");
    //		}
    //	}
    //	else
    //	{
    //		CVLog::Warning(QString("unknown mode: %1, only semantic and box
    // supported!").arg(mode)); 		return;
    //	}

    //	if (!CVTools::FileMappingWriter(filename, (void*)ss.c_str(),
    // strlen(ss.c_str())))
    //	{
    //		CVLog::Warning("save annotation file failed!");
    //		return;
    //	}
    //	CVLog::Print(QString("Save annotation file cost %1
    // s").arg(CVTools::TimeOff()));

    // #else
    //	std::ofstream output(filename.c_str(), std::ios_base::out);
    //	if (mode == 0) // semantic annotation
    //	{
    //		for (size_t i = 0; i < m_capacity; ++i)
    //		{
    //			output << m_labeledCloudIndex[i] << std::endl;
    //		}
    //	}
    //	else if (mode == 1) // bbox annotation
    //	{
    //		for (auto anno : m_annotations) {
    //			output << anno->getBoxLabel().toString() << std::endl;
    //		}
    //	}

    //	output.close();
    // #endif

    CVTools::TimeStart();
    std::string ss;
    ss.reserve(mode == 0 ? m_capacity * 8 : m_annotations.size() * 96);
    if (mode == 0)  // semantic annotation
    {
        for (size_t i = 0; i < m_capacity; ++i) {
            ss += (std::to_string(m_labeledCloudIndex[i]) + "\n");
        }
    } else if (mode == 1)  // bbox annotation
    {
        for (auto anno : m_annotations) {
            ss += (anno->getBoxLabel().toString() + "\n");
        }
    } else {
        CVLog::Warning(
                QString("unknown mode: %1, only semantic and box supported!")
                        .arg(mode));
        return;
    }

    if (!CVTools::QMappingWriter(filename, static_cast<const void*>(ss.c_str()),
                                 ss.size())) {
        CVLog::Warning("save annotation file failed!");
        return;
    }
    CVLog::PrintDebug(
            QString("Save annotation file cost %1 s").arg(CVTools::TimeOff()));
}

bool Annotaions::getAnnotations(std::vector<int>& annos) const {
    if (!m_labeledCloudIndex || m_capacity == 0) return false;

    annos.resize(m_capacity);
    memcpy(annos.data(), m_labeledCloudIndex, m_capacity * sizeof(int));

    return true;
}

std::vector<Annotation*>& Annotaions::getAnnotations() { return m_annotations; }

Annotation* Annotaions::getAnnotation(vtkActor* actor) {
    for (auto* anno : m_annotations) {
        if (anno->getActor() == actor) {
            return anno;
        }
    }
    return nullptr;
}

int Annotaions::getAnnotationIndex(Annotation* anno) {
    int index = -1;
    if (!anno || !anno->getActor()) return index;

    for (auto anno2 : m_annotations) {
        index++;
        if (anno2->getActor() == anno->getActor()) {
            return index;
        }
    }
    return -1;
}

Annotation* Annotaions::getAnnotation(std::size_t index) {
    if (index >= getSize()) return nullptr;
    return m_annotations[static_cast<std::size_t>(index)];
}

void Annotaions::getAnnotations(const std::string& type,
                                std::vector<Annotation*>& annotations) {
    for (auto anno2 : m_annotations) {
        if (anno2->getType() == type) {
            annotations.push_back(anno2);
        }
    }
}

void Annotaions::updateBalloonByIndex(std::size_t index) {
    if (index >= getSize()) return;
    if (!getAnnotation(index) || !getAnnotation(index)->getActor()) return;

    if (m_balloonWidget) {
        m_balloonWidget->RemoveBalloon(getAnnotation(index)->getActor());
        m_balloonWidget->AddBalloon(getAnnotation(index)->getActor(),
                                    getAnnotation(index)->getType().c_str(),
                                    nullptr);
    }
}

void Annotaions::updateBalloonByAnno(Annotation* anno) {
    if (!anno || !m_balloonWidget || !anno->getActor()) return;
    int annIndex = getAnnotationIndex(anno);
    if (annIndex < 0) return;
    updateBalloonByIndex(static_cast<std::size_t>(annIndex));
}
