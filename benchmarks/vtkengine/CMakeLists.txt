set(vtkengine_includes
    ${CMAKE_CURRENT_SOURCE_DIR}/../../libs/VtkEngine
    ${CMAKE_CURRENT_SOURCE_DIR}/../../libs/VtkEngine/VtkRendering/Core
    ${CMAKE_CURRENT_SOURCE_DIR}/../../libs/VtkEngine/VtkUtils)
set(vtkengine_libraries QVTK_ENGINE_LIB CV_DB_LIB CVCoreLib 3rdparty_vtk
    Qt::Core Qt::Gui Qt::Widgets benchmark::benchmark
    cloudviewer_benchmark_utilities)

add_executable(benchmarks_vtkengine Main.cpp SelectionToolsBench.cpp
    AnnotationToolsBench.cpp)
target_include_directories(benchmarks_vtkengine PRIVATE ${vtkengine_includes})
target_link_libraries(benchmarks_vtkengine PRIVATE ${vtkengine_libraries})
cloudviewer_set_benchmark_runtime_layout(benchmarks_vtkengine)
cloudviewer_add_benchmark(NAME vtkengine_cpp_micro SUITE vtkengine KIND micro
    COMMAND benchmarks_vtkengine
    LABELS cpp google-benchmark headless selection annotation
    DESCRIPTION "Headless VtkEngine SelectionTools and 3D AnnotationTools microbenchmarks")

add_executable(benchmarks_vtkengine_graphics GraphicsMain.cpp
    FacetSceneRenderBench.cpp)
target_include_directories(benchmarks_vtkengine_graphics PRIVATE ${vtkengine_includes})
target_link_libraries(benchmarks_vtkengine_graphics PRIVATE ${vtkengine_libraries}
    Qt::OpenGL)
if(USE_QT6)
    target_link_libraries(benchmarks_vtkengine_graphics PRIVATE Qt::OpenGLWidgets)
endif()
cloudviewer_set_benchmark_runtime_layout(benchmarks_vtkengine_graphics)
cloudviewer_add_benchmark(NAME vtkengine_graphics_micro SUITE vtkengine KIND micro
    COMMAND benchmarks_vtkengine_graphics
    LABELS cpp google-benchmark graphics rendering
    DESCRIPTION "VtkEngine facet scene sync and OpenGL frame-time benchmarks")
