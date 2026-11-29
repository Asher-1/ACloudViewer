// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/**
 * @file Cc2Vtk.cpp
 * @brief Implementation of CloudViewer to VTK data conversion.
 */

#include "Cc2Vtk.h"

// CV_DB_LIB
#include <ecvDisplayTools.h>
#include <ecvGenericMesh.h>
#include <ecvHObjectCaster.h>
#include <ecvMaterialSet.h>
#include <ecvNormalVectors.h>
#include <ecvPointCloud.h>
#include <ecvPolyline.h>
#include <ecvScalarField.h>
#include <ecvViewManager.h>

// CV_CORE_LIB
#include <CVLog.h>

// VTK
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkFieldData.h>
#include <vtkFloatArray.h>
#include <vtkIdTypeArray.h>
#include <vtkIntArray.h>
#include <vtkMatrix4x4.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkStringArray.h>
#include <vtkUnsignedCharArray.h>

// LineSet
#include <LineSet.h>

// System
#include <cassert>

namespace Converters {

namespace {

void AddDatasetNameMetadata(vtkPolyData* polydata, const QString& name) {
    if (!polydata || name.isEmpty()) {
        return;
    }

    auto ds = vtkSmartPointer<vtkStringArray>::New();
    ds->SetName("DatasetName");
    ds->SetNumberOfTuples(1);
    ds->SetValue(0, name.toStdString());
    polydata->GetFieldData()->AddArray(ds);
}

void AddHasSourceRGBFlag(vtkPolyData* polydata) {
    if (!polydata) {
        return;
    }

    auto flag = vtkSmartPointer<vtkStringArray>::New();
    flag->SetName("HasSourceRGB");
    flag->SetNumberOfTuples(1);
    flag->SetValue(0, "1");
    polydata->GetFieldData()->AddArray(flag);
}

void AddActiveScalarFieldMetadata(vtkPolyData* polydata,
                                  const ccPointCloud* cloud) {
    if (!polydata || !cloud || !cloud->hasScalarFields()) {
        return;
    }

    const int sfIdx = cloud->getCurrentDisplayedScalarFieldIndex();
    if (sfIdx < 0) {
        return;
    }

    const auto* sf = cloud->getScalarField(sfIdx);
    if (!sf) {
        return;
    }

    auto arr = vtkSmartPointer<vtkStringArray>::New();
    arr->SetName("ActiveScalarField");
    arr->SetNumberOfTuples(1);
    arr->SetValue(0, Cc2Vtk::GetSimplifiedSFName(sf->getName()));
    polydata->GetFieldData()->AddArray(arr);
}

}  // namespace

vtkSmartPointer<vtkPolyData> Cc2Vtk::PointCloudToPolyData(
        const ccPointCloud* cloud,
        bool include_colors,
        bool include_normals,
        bool include_sf,
        bool show_mode,
        bool lightweight) {
    if (!cloud || cloud->size() == 0) {
        return nullptr;
    }

    const unsigned point_count = cloud->size();
    const auto& visibility = cloud->getTheVisibilityArray();
    const bool partial_visibility =
            show_mode && (visibility.size() >= cloud->size());

    // SF flags (computed before visible-count to detect hidden points)
    const bool has_valid_sf = include_sf && cloud->hasScalarFields() &&
                              cloud->getCurrentDisplayedScalarFieldIndex() >= 0;
    cloudViewer::ScalarField* active_sf = nullptr;
    if (has_valid_sf) {
        int sf_idx = cloud->getCurrentDisplayedScalarFieldIndex();
        active_sf = cloud->getScalarField(sf_idx);
    }
    const bool use_sf_colors = has_valid_sf && active_sf != nullptr;
    const bool use_rgb_colors = !use_sf_colors && cloud->hasColors();

    // Hide out-of-range points when the display range has been narrowed
    // AND "show NaN/out of range in grey" is OFF.  When the grey flag is ON,
    // out-of-range points stay in the polydata and receive lightGrey colour
    // from ccScalarField::getColor(), matching CloudCompare behaviour.
    const ccScalarField* active_cc_sf =
            use_sf_colors ? static_cast<const ccScalarField*>(active_sf)
                          : nullptr;
    const ccScalarField::Range* sf_disp_range = nullptr;
    bool sf_hides_points = false;
    if (active_cc_sf) {
        sf_disp_range = &active_cc_sf->displayRange();
        bool range_narrowed = (sf_disp_range->start() > sf_disp_range->min() ||
                               sf_disp_range->stop() < sf_disp_range->max());
        sf_hides_points =
                range_narrowed && !active_cc_sf->areNaNValuesShownInGrey();
    }

    unsigned visible_count = point_count;
    if (partial_visibility || sf_hides_points) {
        visible_count = 0;
        for (unsigned i = 0; i < point_count; ++i) {
            if (partial_visibility && visibility.at(i) != POINT_VISIBLE)
                continue;
            if (sf_hides_points &&
                !sf_disp_range->isInRange(active_sf->getValue(i)))
                continue;
            ++visible_count;
        }
    }

    if (visible_count == 0) {
        // Return an empty (but valid) polydata so the caller can update the
        // actor — returning nullptr would leave the old actor's data intact.
        return vtkSmartPointer<vtkPolyData>::New();
    }

    auto nr = static_cast<vtkIdType>(visible_count);

    // Points
    auto points = vtkSmartPointer<vtkPoints>::New();
    points->SetDataTypeToFloat();
    points->SetNumberOfPoints(nr);
    float* point_data =
            static_cast<vtkFloatArray*>(points->GetData())->GetPointer(0);

    // Colors (RGB scalars)
    vtkSmartPointer<vtkUnsignedCharArray> colors;
    const bool want_colors =
            include_colors && (cloud->hasColors() || has_valid_sf);

    CVLog::PrintDebug(
            "[Cc2Vtk::PointCloudToPolyData] include_sf=%d "
            "hasDisplayedSF=%d hasScalarFields=%d sfIdx=%d "
            "hasColors=%d want_colors=%d has_valid_sf=%d sf_hides=%d",
            include_sf ? 1 : 0, cloud->hasDisplayedScalarField() ? 1 : 0,
            cloud->hasScalarFields() ? 1 : 0,
            cloud->getCurrentDisplayedScalarFieldIndex(),
            cloud->hasColors() ? 1 : 0, want_colors ? 1 : 0,
            has_valid_sf ? 1 : 0, sf_hides_points ? 1 : 0);

    if (want_colors) {
        colors = vtkSmartPointer<vtkUnsignedCharArray>::New();
        colors->SetNumberOfComponents(3);
        colors->SetNumberOfTuples(nr);
        colors->SetName("RGB");
    }

    // Normals
    vtkSmartPointer<vtkFloatArray> normals;
    if (include_normals && cloud->hasNormals()) {
        normals = vtkSmartPointer<vtkFloatArray>::New();
        normals->SetNumberOfComponents(3);
        normals->SetNumberOfTuples(nr);
        normals->SetName("Normals");
    }

    // Track source point index for each VTK point (for selection remapping)
    std::vector<vtkIdType> orig_point_indices;
    if (partial_visibility || sf_hides_points) {
        orig_point_indices.reserve(visible_count);
    }

    // Fill data
    vtkIdType idx = 0;
    for (unsigned i = 0; i < point_count; ++i) {
        if (partial_visibility && visibility.at(i) != POINT_VISIBLE) continue;

        // Skip out-of-range SF points (display range narrowed)
        const ecvColor::Rgb* sf_rgb = nullptr;
        if (use_sf_colors) {
            ScalarType val = active_sf->getValue(i);
            if (sf_hides_points && !sf_disp_range->isInRange(val)) continue;
            sf_rgb = cloud->getScalarValueColor(val);
        }

        const CCVector3* p = cloud->getPoint(i);
        vtkIdType base = idx * 3;
        point_data[base] = static_cast<float>(p->x);
        point_data[base + 1] = static_cast<float>(p->y);
        point_data[base + 2] = static_cast<float>(p->z);

        if (colors) {
            unsigned char* c = colors->GetPointer(base);
            if (sf_rgb) {
                c[0] = sf_rgb->r;
                c[1] = sf_rgb->g;
                c[2] = sf_rgb->b;
            } else if (use_rgb_colors) {
                const ecvColor::Rgb& rgb = cloud->getPointColor(i);
                c[0] = rgb.r;
                c[1] = rgb.g;
                c[2] = rgb.b;
            }
        }

        if (normals) {
            const CCVector3& n = cloud->getPointNormal(i);
            float* nptr = normals->GetPointer(base);
            nptr[0] = static_cast<float>(n.x);
            nptr[1] = static_cast<float>(n.y);
            nptr[2] = static_cast<float>(n.z);
        }

        if (partial_visibility || sf_hides_points) {
            orig_point_indices.push_back(static_cast<vtkIdType>(i));
        }
        ++idx;
    }

    // Vertex cells (one cell per point)
    auto vertices = vtkSmartPointer<vtkCellArray>::New();
    for (vtkIdType i = 0; i < nr; ++i) {
        vertices->InsertNextCell(1);
        vertices->InsertCellPoint(i);
    }

    auto polydata = vtkSmartPointer<vtkPolyData>::New();
    polydata->SetPoints(points);
    polydata->SetVerts(vertices);

    if (colors) {
        polydata->GetPointData()->SetScalars(colors);
    }
    if (normals) {
        polydata->GetPointData()->SetNormals(normals);
    }

    // ParaView-style: Add vtkOriginalPointIds for selection ID remapping.
    // When visibility/SF filtering is active, VTK point index != source index.
    {
        auto origPointIds = vtkSmartPointer<vtkIdTypeArray>::New();
        origPointIds->SetName("vtkOriginalPointIds");
        origPointIds->SetNumberOfComponents(1);
        origPointIds->SetNumberOfTuples(nr);
        if (!orig_point_indices.empty()) {
            for (vtkIdType k = 0; k < nr; ++k) {
                origPointIds->SetValue(k, orig_point_indices[k]);
            }
        } else {
            for (vtkIdType k = 0; k < nr; ++k) {
                origPointIds->SetValue(k, k);
            }
        }
        polydata->GetPointData()->AddArray(origPointIds);
    }

    // Add HasSourceRGB flag for Vtk2Cc reverse conversion
    if (want_colors && cloud->hasColors() && !include_sf) {
        auto flag = vtkSmartPointer<vtkStringArray>::New();
        flag->SetName("HasSourceRGB");
        flag->SetNumberOfTuples(1);
        flag->SetValue(0, "1");
        polydata->GetFieldData()->AddArray(flag);
    }

    // Skip tooltip/selection-only arrays in lightweight mode (slider drag).
    // They are rebuilt on the next full draw cycle after the drag ends.
    if (!lightweight) {
        AddDatasetNameMetadata(polydata, cloud->getName());
        AddActiveScalarFieldMetadata(polydata, cloud);

        // SourceRGB: original per-point colors when SF rendering is active,
        // so the tooltip shows real RGB instead of SF-mapped colors.
        if (use_sf_colors && cloud->hasColors()) {
            auto source_rgb = vtkSmartPointer<vtkUnsignedCharArray>::New();
            source_rgb->SetName("SourceRGB");
            source_rgb->SetNumberOfComponents(3);
            source_rgb->SetNumberOfTuples(nr);
            vtkIdType src_idx = 0;
            for (unsigned i = 0; i < point_count; ++i) {
                if (partial_visibility && visibility.at(i) != POINT_VISIBLE)
                    continue;
                if (sf_hides_points &&
                    !sf_disp_range->isInRange(active_sf->getValue(i)))
                    continue;
                const ecvColor::Rgb& rgb = cloud->getPointColor(i);
                unsigned char* c = source_rgb->GetPointer(src_idx * 3);
                c[0] = rgb.r;
                c[1] = rgb.g;
                c[2] = rgb.b;
                ++src_idx;
            }
            polydata->GetPointData()->AddArray(source_rgb);
        }

        // All scalar fields as separate arrays for tooltip/selection.
        // Uses AddArray (not SetScalars) so the active scalar is untouched.
        {
            unsigned sf_count = cloud->getNumberOfScalarFields();
            for (unsigned sf_i = 0; sf_i < sf_count; ++sf_i) {
                const auto* sf = cloud->getScalarField(sf_i);
                if (!sf) continue;
                std::string sf_name = GetSimplifiedSFName(sf->getName());
                if (polydata->GetPointData()->GetArray(sf_name.c_str()))
                    continue;
                auto vtk_sf = vtkSmartPointer<vtkFloatArray>::New();
                vtk_sf->SetName(sf_name.c_str());
                vtk_sf->SetNumberOfComponents(1);
                vtk_sf->SetNumberOfTuples(nr);
                vtkIdType sf_idx = 0;
                for (unsigned j = 0; j < point_count; ++j) {
                    if (partial_visibility && visibility.at(j) != POINT_VISIBLE)
                        continue;
                    if (sf_hides_points &&
                        !sf_disp_range->isInRange(active_sf->getValue(j)))
                        continue;
                    vtk_sf->SetValue(sf_idx,
                                     static_cast<float>(sf->getValue(j)));
                    ++sf_idx;
                }
                polydata->GetPointData()->AddArray(vtk_sf);
            }
        }
    }

    return polydata;
}

bool Cc2Vtk::GetVtkScalars(const ccPointCloud* cloud,
                           vtkSmartPointer<vtkDataArray>& scalars,
                           bool sf_colors,
                           bool show_mode) {
    if (!cloud) return false;

    const auto& visibility = cloud->getTheVisibilityArray();
    const bool partial = show_mode && (visibility.size() >= cloud->size());
    const unsigned point_count = cloud->size();

    unsigned nr_points = point_count;
    if (partial) {
        nr_points = 0;
        for (unsigned i = 0; i < point_count; ++i) {
            if (visibility.at(i) == POINT_VISIBLE) ++nr_points;
        }
    }

    if (!scalars) scalars = vtkSmartPointer<vtkUnsignedCharArray>::New();
    scalars->SetNumberOfComponents(3);
    auto* char_array = static_cast<vtkUnsignedCharArray*>(scalars.Get());
    char_array->SetNumberOfTuples(static_cast<vtkIdType>(nr_points));
    unsigned char* colors = char_array->GetPointer(0);

    int j = 0;
    if (cloud->hasScalarFields() && sf_colors) {
        int sf_idx = cloud->getCurrentDisplayedScalarFieldIndex();
        if (sf_idx < 0) return false;
        auto* sf = cloud->getScalarField(sf_idx);
        if (!sf) return false;
        for (unsigned cp = 0; cp < point_count; ++cp) {
            if (partial && visibility.at(cp) != POINT_VISIBLE) continue;
            const ecvColor::Rgb* rgb =
                    cloud->getScalarValueColor(sf->getValue(cp));
            if (rgb) {
                colors[j] = rgb->r;
                colors[j + 1] = rgb->g;
                colors[j + 2] = rgb->b;
            } else {
                colors[j] = colors[j + 1] = colors[j + 2] = 0;
            }
            j += 3;
        }
    } else if (cloud->hasColors()) {
        for (unsigned cp = 0; cp < point_count; ++cp) {
            if (partial && visibility.at(cp) != POINT_VISIBLE) continue;
            const ecvColor::Rgb& rgb = cloud->getPointColor(cp);
            colors[j] = rgb.r;
            colors[j + 1] = rgb.g;
            colors[j + 2] = rgb.b;
            j += 3;
        }
    } else {
        return false;
    }

    return true;
}

vtkSmartPointer<vtkPolyData> Cc2Vtk::MeshToPolyData(
        const ccPointCloud* vertex_cloud, ccGenericMesh* mesh) {
    if (!mesh || !vertex_cloud) return {};

    const unsigned tri_count = mesh->size();
    if (tri_count == 0) return {};

    const std::size_t dim = static_cast<std::size_t>(
            mesh->getTriangleVertIndexes(0)->getDimension());

    const auto& vis = vertex_cloud->getTheVisibilityArray();
    const bool vis_filter = (vis.size() >= vertex_cloud->size());

    const bool show_sf = mesh->hasDisplayedScalarField() && mesh->sfShown();
    const bool show_colors =
            show_sf || (mesh->hasColors() && mesh->colorsShown());
    const bool has_normals_export = mesh->hasTriNormals() || mesh->hasNormals();

    // SF hiding: skip triangles when any vertex is outside the narrowed
    // display range AND "show NaN/out of range in grey" is OFF.
    // When the grey flag is ON, out-of-range faces stay and receive
    // lightGrey vertex colours, matching CloudCompare behaviour.
    const ccScalarField* displayed_sf =
            show_sf ? vertex_cloud->getCurrentDisplayedScalarField() : nullptr;
    const ccScalarField::Range* mesh_sf_disp = nullptr;
    bool sf_hides_faces = false;
    if (displayed_sf) {
        mesh_sf_disp = &displayed_sf->displayRange();
        bool range_narrowed = (mesh_sf_disp->start() > mesh_sf_disp->min() ||
                               mesh_sf_disp->stop() < mesh_sf_disp->max());
        sf_hides_faces =
                range_narrowed && !displayed_sf->areNaNValuesShownInGrey();
    }

    const bool may_skip = vis_filter || sf_hides_faces;

    const std::size_t max_pts = static_cast<std::size_t>(tri_count) * dim;
    const auto max_vtk = static_cast<vtkIdType>(max_pts);

    auto poly_points = vtkSmartPointer<vtkPoints>::New();
    poly_points->SetNumberOfPoints(max_vtk);

    vtkSmartPointer<vtkUnsignedCharArray> colors;
    if (show_colors) {
        colors = vtkSmartPointer<vtkUnsignedCharArray>::New();
        colors->SetNumberOfComponents(3);
        colors->SetNumberOfTuples(max_vtk);
        colors->SetName("RGB");
    }

    vtkSmartPointer<vtkFloatArray> normals;
    if (has_normals_export) {
        normals = vtkSmartPointer<vtkFloatArray>::New();
        normals->SetNumberOfComponents(3);
        normals->SetNumberOfTuples(max_vtk);
        normals->SetName("Normals");
    }

    auto polys = vtkSmartPointer<vtkCellArray>::New();
    polys->AllocateEstimate(static_cast<vtkIdType>(tri_count), 3);

    vtkSmartPointer<vtkIntArray> materialIndices;
    if (mesh->hasMaterials()) {
        materialIndices = vtkSmartPointer<vtkIntArray>::New();
        materialIndices->SetName("MaterialIndex");
        materialIndices->SetNumberOfComponents(1);
    }

    const NormsIndexesTableType* tri_norms = mesh->getTriNormsTable();
    NormsIndexesTableType* norms_table = nullptr;
    ccNormalVectors* compressed_norms = nullptr;
    if (has_normals_export) {
        norms_table = vertex_cloud->normals();
        compressed_norms = ccNormalVectors::GetUniqueInstance();
    }

    // Track which source triangles survived filtering so that auxiliary
    // arrays (SourceRGB, per-SF, TCoords) below can be built with the
    // same compact indexing.
    std::vector<unsigned> kept_tri_indices;
    if (may_skip) {
        kept_tri_indices.reserve(tri_count);
    }

    vtkIdType vtk_pt_idx = 0;

    for (unsigned n = 0; n < tri_count; ++n) {
        const cloudViewer::VerticesIndexes* tsi =
                mesh->getTriangleVertIndexes(n);
        if (vis_filter) {
            if (vis[tsi->i1] != POINT_VISIBLE ||
                vis[tsi->i2] != POINT_VISIBLE || vis[tsi->i3] != POINT_VISIBLE)
                continue;
        }

        if (sf_hides_faces) {
            bool hidden = false;
            for (std::size_t vi = 0; vi < dim; ++vi) {
                if (!mesh_sf_disp->isInRange(
                            displayed_sf->getValue(tsi->i[vi]))) {
                    hidden = true;
                    break;
                }
            }
            if (hidden) continue;
        }

        if (may_skip) {
            kept_tri_indices.push_back(n);
        }

        auto base = vtk_pt_idx;

        const PointCoordinateType* N1 = nullptr;
        const PointCoordinateType* N2 = nullptr;
        const PointCoordinateType* N3 = nullptr;

        if (has_normals_export) {
            bool use_tri = mesh->hasTriNormals() && tri_norms;
            if (use_tri) {
                int n1 = 0, n2 = 0, n3 = 0;
                mesh->getTriangleNormalIndexes(n, n1, n2, n3);
                N1 = (n1 >= 0 ? ccNormalVectors::GetNormal(tri_norms->at(n1)).u
                              : nullptr);
                N2 = (n1 == n2 ? N1
                      : n2 >= 0
                              ? ccNormalVectors::GetNormal(tri_norms->at(n2)).u
                              : nullptr);
                N3 = (n1 == n3 ? N1
                      : n3 >= 0
                              ? ccNormalVectors::GetNormal(tri_norms->at(n3)).u
                              : nullptr);
            } else if (norms_table && compressed_norms) {
                N1 = compressed_norms->getNormal(norms_table->at(tsi->i1)).u;
                N2 = compressed_norms->getNormal(norms_table->at(tsi->i2)).u;
                N3 = compressed_norms->getNormal(norms_table->at(tsi->i3)).u;
            }
        }

        for (std::size_t vi = 0; vi < dim; ++vi) {
            auto pt_idx = base + static_cast<vtkIdType>(vi);
            unsigned vert_idx = tsi->i[vi];

            const CCVector3* p = vertex_cloud->getPoint(vert_idx);
            poly_points->SetPoint(pt_idx, p->x, p->y, p->z);

            if (colors) {
                const ecvColor::Rgb* rgb = nullptr;
                if (show_sf) {
                    rgb = displayed_sf ? displayed_sf->getValueColor(vert_idx)
                                       : nullptr;
                } else {
                    rgb = &vertex_cloud->rgbColors()->at(vert_idx);
                }
                if (rgb) {
                    unsigned char* c = colors->GetPointer(pt_idx * 3);
                    c[0] = rgb->r;
                    c[1] = rgb->g;
                    c[2] = rgb->b;
                }
            }

            if (normals) {
                const PointCoordinateType* N =
                        (vi == 0 ? N1 : (vi == 1 ? N2 : N3));
                float* nptr = normals->GetPointer(pt_idx * 3);
                if (N) {
                    nptr[0] = static_cast<float>(N[0]);
                    nptr[1] = static_cast<float>(N[1]);
                    nptr[2] = static_cast<float>(N[2]);
                } else {
                    nptr[0] = nptr[1] = nptr[2] = 0.0f;
                }
            }
        }

        polys->InsertNextCell(3);
        polys->InsertCellPoint(base + 0);
        polys->InsertCellPoint(base + 1);
        polys->InsertCellPoint(base + 2);

        if (materialIndices) {
            materialIndices->InsertNextValue(mesh->getTriangleMtlIndex(n));
        }

        vtk_pt_idx += static_cast<vtkIdType>(dim);
    }

    const auto actual_pts = vtk_pt_idx;

    if (may_skip && actual_pts < max_vtk) {
        poly_points->GetData()->Resize(actual_pts);
        poly_points->SetNumberOfPoints(actual_pts);
        if (colors) {
            colors->Resize(actual_pts);
            colors->SetNumberOfTuples(actual_pts);
        }
        if (normals) {
            normals->Resize(actual_pts);
            normals->SetNumberOfTuples(actual_pts);
        }
    }

    auto polydata = vtkSmartPointer<vtkPolyData>::New();
    polydata->SetPoints(poly_points);
    polydata->SetPolys(polys);

    if (colors) {
        polydata->GetPointData()->SetScalars(colors);
    }
    if (normals) {
        polydata->GetPointData()->SetNormals(normals);
    }
    if (materialIndices && materialIndices->GetNumberOfTuples() > 0) {
        polydata->GetCellData()->AddArray(materialIndices);
    }

    // ParaView-style: Add original ID arrays so that hardware-selected VTK IDs
    // can be mapped back to source ccMesh/ccPointCloud indices.
    {
        auto origCellIds = vtkSmartPointer<vtkIdTypeArray>::New();
        origCellIds->SetName("vtkOriginalCellIds");
        origCellIds->SetNumberOfComponents(1);
        if (may_skip) {
            origCellIds->SetNumberOfTuples(
                    static_cast<vtkIdType>(kept_tri_indices.size()));
            for (vtkIdType k = 0;
                 k < static_cast<vtkIdType>(kept_tri_indices.size()); ++k) {
                origCellIds->SetValue(
                        k, static_cast<vtkIdType>(kept_tri_indices[k]));
            }
        } else {
            origCellIds->SetNumberOfTuples(static_cast<vtkIdType>(tri_count));
            for (vtkIdType k = 0; k < static_cast<vtkIdType>(tri_count); ++k) {
                origCellIds->SetValue(k, k);
            }
        }
        polydata->GetCellData()->AddArray(origCellIds);
    }

    AddDatasetNameMetadata(polydata, mesh->getName());
    AddActiveScalarFieldMetadata(polydata, vertex_cloud);

    if (show_colors && !show_sf && vertex_cloud->hasColors()) {
        AddHasSourceRGBFlag(polydata);
    }

    // Helper: iterate over the kept triangles (compact indexing).  When no
    // triangles were skipped, `kept_tri_indices` is empty and we fall back
    // to the full [0, tri_count) range — same cost as the original code.
    const auto iterate_kept = [&](auto&& per_tri_fn) {
        if (may_skip) {
            vtkIdType base = 0;
            for (unsigned src_n : kept_tri_indices) {
                per_tri_fn(src_n, base);
                base += static_cast<vtkIdType>(dim);
            }
        } else {
            for (unsigned n = 0; n < tri_count; ++n) {
                auto base =
                        static_cast<vtkIdType>(n) * static_cast<vtkIdType>(dim);
                per_tri_fn(n, base);
            }
        }
    };

    // vtkOriginalPointIds: maps VTK point index -> source cloud point index
    {
        auto origPointIds = vtkSmartPointer<vtkIdTypeArray>::New();
        origPointIds->SetName("vtkOriginalPointIds");
        origPointIds->SetNumberOfComponents(1);
        origPointIds->SetNumberOfTuples(actual_pts);
        iterate_kept([&](unsigned src_n, vtkIdType base) {
            const cloudViewer::VerticesIndexes* tsi2 =
                    mesh->getTriangleVertIndexes(src_n);
            for (std::size_t vi = 0; vi < dim; ++vi) {
                origPointIds->SetValue(base + static_cast<vtkIdType>(vi),
                                       static_cast<vtkIdType>(tsi2->i[vi]));
            }
        });
        polydata->GetPointData()->AddArray(origPointIds);
    }

    // SourceRGB: original per-vertex colors when SF rendering is active,
    // so the tooltip shows real RGB instead of SF-mapped colors.
    if (show_sf && vertex_cloud->hasColors()) {
        auto source_rgb = vtkSmartPointer<vtkUnsignedCharArray>::New();
        source_rgb->SetName("SourceRGB");
        source_rgb->SetNumberOfComponents(3);
        source_rgb->SetNumberOfTuples(actual_pts);
        iterate_kept([&](unsigned src_n, vtkIdType base) {
            const cloudViewer::VerticesIndexes* tsi =
                    mesh->getTriangleVertIndexes(src_n);
            for (std::size_t vi = 0; vi < dim; ++vi) {
                const ecvColor::Rgb& rgb =
                        vertex_cloud->getPointColor(tsi->i[vi]);
                unsigned char* c = source_rgb->GetPointer(
                        (base + static_cast<vtkIdType>(vi)) * 3);
                c[0] = rgb.r;
                c[1] = rgb.g;
                c[2] = rgb.b;
            }
        });
        polydata->GetPointData()->AddArray(source_rgb);
    }

    // All scalar fields as separate arrays for tooltip/selection.
    // Uses AddArray (not SetScalars) so the active scalar is untouched.
    {
        unsigned sf_count = vertex_cloud->getNumberOfScalarFields();
        for (unsigned sf_i = 0; sf_i < sf_count; ++sf_i) {
            const auto* sf = vertex_cloud->getScalarField(sf_i);
            if (!sf) continue;
            std::string sf_name = GetSimplifiedSFName(sf->getName());
            if (polydata->GetPointData()->GetArray(sf_name.c_str())) continue;
            auto vtk_sf = vtkSmartPointer<vtkFloatArray>::New();
            vtk_sf->SetName(sf_name.c_str());
            vtk_sf->SetNumberOfComponents(1);
            vtk_sf->SetNumberOfTuples(actual_pts);
            iterate_kept([&](unsigned src_n, vtkIdType base) {
                const cloudViewer::VerticesIndexes* tsi =
                        mesh->getTriangleVertIndexes(src_n);
                for (std::size_t vi = 0; vi < dim; ++vi) {
                    vtk_sf->SetValue(
                            base + static_cast<vtkIdType>(vi),
                            static_cast<float>(sf->getValue(tsi->i[vi])));
                }
            });
            polydata->GetPointData()->AddArray(vtk_sf);
        }
    }

    // Texture coordinates for tooltip/selection
    if (mesh->hasTextures() && mesh->hasPerTriangleTexCoordIndexes()) {
        auto tcoords = vtkSmartPointer<vtkFloatArray>::New();
        tcoords->SetName("TCoords");
        tcoords->SetNumberOfComponents(2);
        tcoords->SetNumberOfTuples(actual_pts);
        tcoords->FillComponent(0, 0.0);
        tcoords->FillComponent(1, 0.0);
        iterate_kept([&](unsigned src_n, vtkIdType base) {
            TexCoords2D* tx1 = nullptr;
            TexCoords2D* tx2 = nullptr;
            TexCoords2D* tx3 = nullptr;
            mesh->getTriangleTexCoordinates(src_n, tx1, tx2, tx3);
            TexCoords2D* txs[] = {tx1, tx2, tx3};
            for (std::size_t vi = 0; vi < dim; ++vi) {
                if (txs[vi]) {
                    auto idx = base + static_cast<vtkIdType>(vi);
                    tcoords->SetComponent(idx, 0, txs[vi]->tx);
                    tcoords->SetComponent(idx, 1, txs[vi]->ty);
                }
            }
        });
        polydata->GetPointData()->SetTCoords(tcoords);
    }

    return polydata;
}

bool Cc2Vtk::TextureMeshToPolyData(
        const ccPointCloud* vertex_cloud,
        ccGenericMesh* mesh,
        vtkSmartPointer<vtkPolyData>& polydata,
        vtkSmartPointer<vtkMatrix4x4>& transformation,
        std::vector<std::vector<Eigen::Vector2f>>& tex_coordinates) {
    if (!mesh || !vertex_cloud) return false;

    polydata = MeshToPolyData(vertex_cloud, mesh);
    if (!polydata) return false;

    bool apply_materials = mesh->hasMaterials() && mesh->materialsShown();
    bool show_textures = mesh->hasTextures() && mesh->materialsShown();
    if (!apply_materials && !show_textures) return false;

    const unsigned tri_count = mesh->size();
    if (tri_count == 0) return false;

    const std::size_t dim = static_cast<std::size_t>(
            mesh->getTriangleVertIndexes(0)->getDimension());

    const auto& vis = mesh->getAssociatedCloud()->getTheVisibilityArray();
    const bool vis_filter = (vis.size() >= mesh->getAssociatedCloud()->size());

    const bool show_sf = mesh->hasDisplayedScalarField() && mesh->sfShown();
    const ccScalarField* displayed_sf =
            show_sf ? vertex_cloud->getCurrentDisplayedScalarField() : nullptr;
    const ccScalarField::Range* mesh_sf_disp = nullptr;
    bool sf_hides_faces = false;
    if (displayed_sf) {
        mesh_sf_disp = &displayed_sf->displayRange();
        bool range_narrowed = (mesh_sf_disp->start() > mesh_sf_disp->min() ||
                               mesh_sf_disp->stop() < mesh_sf_disp->max());
        sf_hides_faces =
                range_narrowed && !displayed_sf->areNaNValuesShownInGrey();
    }

    const ccMaterialSet* materials = mesh->getMaterialSet();
    assert(materials);

    std::vector<std::vector<Eigen::Vector2f>> mat_tex_coords;
    // Compact mapping: kept_tri_mat[k] = material group index for the k-th
    // triangle that survived filtering (same order as MeshToPolyData).
    std::vector<int> kept_tri_mat;
    kept_tri_mat.reserve(tri_count);

    int last_mat = -1;
    int current_mat = -1;

    for (unsigned n = 0; n < tri_count; ++n) {
        const cloudViewer::VerticesIndexes* tsi =
                mesh->getTriangleVertIndexes(n);
        if (vis_filter) {
            if (vis[tsi->i1] != POINT_VISIBLE ||
                vis[tsi->i2] != POINT_VISIBLE || vis[tsi->i3] != POINT_VISIBLE)
                continue;
        }

        if (sf_hides_faces) {
            bool hidden = false;
            for (std::size_t vi = 0; vi < dim; ++vi) {
                if (!mesh_sf_disp->isInRange(
                            displayed_sf->getValue(tsi->i[vi]))) {
                    hidden = true;
                    break;
                }
            }
            if (hidden) continue;
        }

        int new_mat = mesh->getTriangleMtlIndex(n);
        if (last_mat != new_mat) {
            current_mat = static_cast<int>(mat_tex_coords.size());
            mat_tex_coords.emplace_back();
            last_mat = new_mat;
        }

        kept_tri_mat.push_back(current_mat);

        if (show_textures && current_mat >= 0) {
            TexCoords2D* tx1 = nullptr;
            TexCoords2D* tx2 = nullptr;
            TexCoords2D* tx3 = nullptr;
            mesh->getTriangleTexCoordinates(n, tx1, tx2, tx3);
            if (tx1 && tx2 && tx3) {
                mat_tex_coords[current_mat].emplace_back(tx1->tx, tx1->ty);
                mat_tex_coords[current_mat].emplace_back(tx2->tx, tx2->ty);
                mat_tex_coords[current_mat].emplace_back(tx3->tx, tx3->ty);
            } else {
                for (int k = 0; k < 3; ++k)
                    mat_tex_coords[current_mat].emplace_back(0.0f, 0.0f);
            }
        } else if (current_mat >= 0) {
            for (int k = 0; k < 3; ++k)
                mat_tex_coords[current_mat].emplace_back(0.0f, 0.0f);
        }
    }

    vtkIdType num_pts = polydata->GetNumberOfPoints();
    tex_coordinates.clear();
    tex_coordinates.resize(mat_tex_coords.size());

    std::vector<size_t> mat_coord_idx(mat_tex_coords.size(), 0);

    for (vtkIdType pt = 0; pt < num_pts; ++pt) {
        int compact_tri = static_cast<int>(pt) / static_cast<int>(dim);
        int mat_idx = (compact_tri < static_cast<int>(kept_tri_mat.size()))
                              ? kept_tri_mat[compact_tri]
                              : -1;

        for (size_t m = 0; m < mat_tex_coords.size(); ++m) {
            if (static_cast<int>(m) == mat_idx &&
                mat_coord_idx[m] < mat_tex_coords[m].size()) {
                tex_coordinates[m].push_back(
                        mat_tex_coords[m][mat_coord_idx[m]]);
                mat_coord_idx[m]++;
            } else {
                tex_coordinates[m].emplace_back(-1.0f, -1.0f);
            }
        }
    }

    if (materials && materials->size() > 0) {
        QString mtl_file;
        QVariant mtl_data = mesh->getMetaData("MTL_FILENAME");
        if (mtl_data.isValid() && !mtl_data.toString().isEmpty())
            mtl_file = mtl_data.toString();
        else
            mtl_file = materials->at(0)->getName();

        auto lib_arr = vtkSmartPointer<vtkStringArray>::New();
        lib_arr->SetName("MaterialLibraries");
        lib_arr->SetNumberOfTuples(1);
        lib_arr->SetValue(0, mtl_file.toStdString());
        polydata->GetFieldData()->AddArray(lib_arr);

        auto names_arr = vtkSmartPointer<vtkStringArray>::New();
        names_arr->SetName("MaterialNames");
        names_arr->SetNumberOfComponents(1);
        names_arr->SetNumberOfTuples(materials->size());
        for (size_t i = 0; i < materials->size(); ++i)
            names_arr->SetValue(i, materials->at(i)->getName().toStdString());
        polydata->GetFieldData()->AddArray(names_arr);
    }

    transformation = vtkSmartPointer<vtkMatrix4x4>::New();
    transformation->Identity();
    return true;
}

vtkSmartPointer<vtkPolyData> Cc2Vtk::PolylineToPolyData(
        const ccPolyline* polyline) {
    if (!polyline || polyline->size() < 2) return {};

    const unsigned count = polyline->size();
    auto points = vtkSmartPointer<vtkPoints>::New();
    points->SetNumberOfPoints(static_cast<vtkIdType>(count));

    for (unsigned i = 0; i < count; ++i) {
        const CCVector3* pp = polyline->getPoint(i);
        CCVector3d out;
        if (polyline->is2DMode()) {
            ecvGenericGLDisplay* disp = polyline->getDisplay();
            if (!disp) disp = ecvViewManager::instance().getEffectiveView();
            if (auto* dt = dynamic_cast<ecvDisplayTools*>(disp))
                dt->toWorldPoint(*pp, out);
            else
                out = CCVector3d::fromArray(pp->u);
        } else {
            out = CCVector3d::fromArray(pp->u);
        }
        points->SetPoint(static_cast<vtkIdType>(i), out.x, out.y, out.z);
    }

    auto lines = vtkSmartPointer<vtkCellArray>::New();
    bool closed = polyline->isClosed();
    vtkIdType seg_count = closed ? static_cast<vtkIdType>(count)
                                 : static_cast<vtkIdType>(count) - 1;
    for (vtkIdType i = 0; i < seg_count; ++i) {
        lines->InsertNextCell(2);
        lines->InsertCellPoint(i);
        lines->InsertCellPoint((i + 1) % static_cast<vtkIdType>(count));
    }

    auto polydata = vtkSmartPointer<vtkPolyData>::New();
    polydata->SetPoints(points);
    polydata->SetLines(lines);

    // Per-vertex RGBA: the polyline vertex colors live in the associated
    // cloud (ccPolyline::hasColors). Unsigned char 4-component point
    // scalars render as direct colors (0-255) with per-vertex alpha in the
    // VTK line pipeline, so callers can fade individual vertices (trail
    // recency ramps) instead of being limited to the uniform color.
    // A ccPolyline is a ReferenceCloud: local index i maps into the cloud
    // through getPointGlobalIndex(i) exactly as getPoint(i) does, so the
    // color lookup must use the global index to stay aligned for polylines
    // referencing a subset of a shared colored cloud (e.g. loaded from a
    // project file). An overridden (selected/temp) color takes precedence
    // over per-vertex colors: skip the scalars so addPolyline's uniform
    // SetColor resolves the highlight.
    const auto* vertices =
            dynamic_cast<const ccPointCloud*>(polyline->getAssociatedCloud());
    if (vertices && vertices->hasColors() && !polyline->isColorOverridden()) {
        auto rgba = vtkSmartPointer<vtkUnsignedCharArray>::New();
        rgba->SetNumberOfComponents(4);
        rgba->SetNumberOfTuples(static_cast<vtkIdType>(count));
        rgba->SetName("RGBA");
        for (unsigned i = 0; i < count; ++i) {
            const ecvColor::Rgba col = vertices->getPointColorRgba(
                    polyline->getPointGlobalIndex(i));
            rgba->SetComponent(static_cast<vtkIdType>(i), 0, col.r);
            rgba->SetComponent(static_cast<vtkIdType>(i), 1, col.g);
            rgba->SetComponent(static_cast<vtkIdType>(i), 2, col.b);
            rgba->SetComponent(static_cast<vtkIdType>(i), 3, col.a);
        }
        polydata->GetPointData()->SetScalars(rgba);
    }
    return polydata;
}

vtkSmartPointer<vtkPolyData> Cc2Vtk::LineSetToPolyData(
        const cloudViewer::geometry::LineSet* lineset) {
    if (!lineset) return {};

    const auto& pts = lineset->points_;
    const auto& lns = lineset->lines_;
    if (pts.empty() || lns.empty()) return {};

    auto vtk_points = vtkSmartPointer<vtkPoints>::New();
    vtk_points->SetNumberOfPoints(static_cast<vtkIdType>(pts.size()));
    for (size_t i = 0; i < pts.size(); ++i) {
        CCVector3d out;
        if (lineset->is2DMode()) {
            const CCVector3 pp(static_cast<PointCoordinateType>(pts[i].x()),
                               static_cast<PointCoordinateType>(pts[i].y()),
                               static_cast<PointCoordinateType>(pts[i].z()));
            ecvGenericGLDisplay* disp = lineset->getDisplay();
            if (!disp) disp = ecvViewManager::instance().getEffectiveView();
            if (auto* dt = dynamic_cast<ecvDisplayTools*>(disp))
                dt->toWorldPoint(pp, out);
            else
                out = CCVector3d(pts[i].x(), pts[i].y(), pts[i].z());
        } else {
            out = CCVector3d(pts[i].x(), pts[i].y(), pts[i].z());
        }
        vtk_points->SetPoint(static_cast<vtkIdType>(i), out.x, out.y, out.z);
    }

    auto vtk_lines = vtkSmartPointer<vtkCellArray>::New();
    for (size_t i = 0; i < lns.size(); ++i) {
        vtk_lines->InsertNextCell(2);
        vtk_lines->InsertCellPoint(static_cast<vtkIdType>(lns[i].x()));
        vtk_lines->InsertCellPoint(static_cast<vtkIdType>(lns[i].y()));
    }

    vtkSmartPointer<vtkUnsignedCharArray> colors;
    if (!lineset->colors_.empty() && lineset->colors_.size() == lns.size()) {
        colors = vtkSmartPointer<vtkUnsignedCharArray>::New();
        colors->SetNumberOfComponents(3);
        colors->SetNumberOfTuples(static_cast<vtkIdType>(lns.size()));
        for (size_t i = 0; i < lns.size(); ++i) {
            const auto& c = lineset->colors_[i];
            unsigned char rgb[3] = {static_cast<unsigned char>(c.x() * 255),
                                    static_cast<unsigned char>(c.y() * 255),
                                    static_cast<unsigned char>(c.z() * 255)};
            colors->SetTypedTuple(static_cast<vtkIdType>(i), rgb);
        }
    }

    auto polydata = vtkSmartPointer<vtkPolyData>::New();
    polydata->SetPoints(vtk_points);
    polydata->SetLines(vtk_lines);
    if (colors) {
        polydata->GetCellData()->SetScalars(colors);
    }
    return polydata;
}

void Cc2Vtk::AddScalarFieldToPolyData(vtkPolyData* polydata,
                                      const ccPointCloud* cloud,
                                      int scalar_field_index) {
    if (!polydata || !cloud) return;
    if (scalar_field_index < 0 ||
        scalar_field_index >=
                static_cast<int>(cloud->getNumberOfScalarFields()))
        return;

    auto* sf = cloud->getScalarField(scalar_field_index);
    if (!sf) return;

    std::string name = GetSimplifiedSFName(sf->getName());
    vtkIdType n_pts = polydata->GetNumberOfPoints();
    vtkIdType sf_count = static_cast<vtkIdType>(sf->size());

    if (n_pts != sf_count) {
        CVLog::Warning(
                QString("[Cc2Vtk::AddScalarFieldToPolyData] Size mismatch: "
                        "polydata=%1, SF=%2")
                        .arg(n_pts)
                        .arg(sf_count));
        return;
    }

    auto existing = polydata->GetPointData()->GetArray(name.c_str());
    if (existing) return;

    auto arr = vtkSmartPointer<vtkFloatArray>::New();
    arr->SetName(name.c_str());
    arr->SetNumberOfComponents(1);
    arr->SetNumberOfTuples(n_pts);
    for (vtkIdType i = 0; i < n_pts; ++i) {
        arr->SetValue(i, sf->getValue(static_cast<unsigned>(i)));
    }
    polydata->GetPointData()->AddArray(arr);

    auto ds_name_arr = vtkStringArray::SafeDownCast(
            polydata->GetFieldData()->GetAbstractArray("DatasetName"));
    if (!ds_name_arr) {
        QString cloud_name = cloud->getName();
        if (!cloud_name.isEmpty()) {
            auto ds = vtkSmartPointer<vtkStringArray>::New();
            ds->SetName("DatasetName");
            ds->SetNumberOfTuples(1);
            ds->SetValue(0, cloud_name.toStdString());
            polydata->GetFieldData()->AddArray(ds);
        }
    }
}

std::string Cc2Vtk::GetSimplifiedSFName(const std::string& cc_sf_name) {
    QString simplified = QString::fromStdString(cc_sf_name).simplified();
    simplified.replace(' ', '_');
    return simplified.toStdString();
}

}  // namespace Converters
