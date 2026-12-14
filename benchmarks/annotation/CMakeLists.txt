set(QAL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../plugins/core/Standard/qAnyLabeling)
set(annotation_sources)
foreach(component AnnotationMask MaskPolygon AnnotationExporter AnnotationPose
    AnnotationYaml AnnotationImporter AnnotationMot AnnotationOdvg AnnotationVlm
    AnnotationPpocr AnnotationDocument AnnotationCuboid PointCloudCuboid PointCloudDocument)
    list(APPEND annotation_sources ${QAL_DIR}/src/${component}.cpp)
endforeach()
set(annotation_includes ${QAL_DIR}/include ${QAL_DIR}/../qRelateAnything/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../core/AICore/include)
set(annotation_libraries Qt::Core Qt::Gui Qt::Widgets benchmark::benchmark
    cloudviewer_benchmark_utilities)
add_executable(benchmarks_annotation Main.cpp Annotation2DBench.cpp
    PointCloudAnnotationBench.cpp ${annotation_sources})
target_include_directories(benchmarks_annotation PRIVATE ${annotation_includes})
target_link_libraries(benchmarks_annotation PRIVATE ${annotation_libraries})
if(TARGET 3rdparty_opencv)
    target_link_libraries(benchmarks_annotation PRIVATE 3rdparty_opencv)
    target_compile_definitions(benchmarks_annotation PRIVATE QANYLABELING_HAS_OPENCV_MASK)
endif()
cloudviewer_set_benchmark_runtime_layout(benchmarks_annotation)
cloudviewer_add_benchmark(NAME annotation_cpp_micro SUITE annotation KIND micro
    COMMAND benchmarks_annotation
    LABELS cpp google-benchmark headless annotation qanylabeling
    DESCRIPTION "Headless 2D/3D qAnyLabeling mask, polygon, exporter/importer, cuboid, and point-cloud document benchmarks")

add_executable(benchmarks_annotation_canvas CanvasMain.cpp AnnotationCanvasBench.cpp
    ${QAL_DIR}/src/AnnotationCanvas.cpp ${QAL_DIR}/include/AnnotationCanvas.h
    ${QAL_DIR}/src/AnnotationCuboid.cpp ${QAL_DIR}/src/MaskPolygon.cpp)
set_target_properties(benchmarks_annotation_canvas PROPERTIES AUTOMOC ON)
target_include_directories(benchmarks_annotation_canvas PRIVATE ${annotation_includes}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../libs/CV_db/include)
target_link_libraries(benchmarks_annotation_canvas PRIVATE CV_DB_LIB CVCoreLib
    ${annotation_libraries})
cloudviewer_set_benchmark_runtime_layout(benchmarks_annotation_canvas)
cloudviewer_add_benchmark(NAME annotation_canvas_micro SUITE annotation KIND micro
    COMMAND benchmarks_annotation_canvas
    LABELS cpp google-benchmark graphics annotation qanylabeling canvas
    DESCRIPTION "AnnotationCanvas paint and hit-test interaction benchmarks")
